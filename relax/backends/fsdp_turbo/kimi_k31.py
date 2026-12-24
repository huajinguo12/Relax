# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Kimi K3.1 Pro multimodal SFT on native FSDPTurbo."""

from argparse import Namespace
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F


def is_kimi_k31(config: Any) -> bool:
    return getattr(config, "model_type", None) in ("kimi_k31", "kimi_k31_pro")


def compact_image_tokens(
    ids: torch.Tensor, grid: torch.Tensor, placeholder: int, merge: tuple[int, int]
) -> torch.Tensor:
    """Keep one marker per image, even for adjacent images without
    separators."""
    if grid.ndim != 2 or grid.shape[1] != 3 or grid.shape[0] == 0:
        raise ValueError("Kimi requires image_grid_thw with shape [images, 3]")
    # Temporal pooling precedes the spatial merger. Each row contributes H*W/(kh*kw) tokens.
    heights, widths = grid[:, 1], grid[:, 2]
    lengths = (heights // merge[0]) * (widths // merge[1])
    positions = torch.where(ids == placeholder)[0]
    starts = lengths.cumsum(0) - lengths
    valid = (heights % merge[0] == 0) & (widths % merge[1] == 0) & (heights > 0) & (widths > 0) & (grid[:, 0] == 1)
    if not valid.all() or lengths.sum() != positions.numel():
        raise ValueError("Kimi image grid/token mismatch")
    first = positions.index_select(0, starts.long())
    last = positions.index_select(0, (starts + lengths - 1).long())
    if not (last - first + 1 == lengths).all():
        raise ValueError("Non-contiguous Kimi image tokens")
    keep = ids != placeholder
    keep[first] = True
    return ids[keep]


def kimi_token_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    multimodal: dict[str, torch.Tensor],
    device: torch.device,
    *,
    cp_group: torch.distributed.ProcessGroup | None = None,
    chunk_loss_size: int | None = None,
    chunk_loss_grad_scale: float | None = None,
) -> torch.Tensor:
    """Run the compact HF forward, but score positions in Relax's expanded
    sequence."""
    if input_ids.size(0) > 2:
        raise ValueError("Kimi supports at most two samples per microbatch")
    if input_ids.size(0) > 1 and chunk_loss_size is None:
        raise ValueError("Kimi multi-sample training requires ChunkLoss")
    inner = model.model
    config = inner.config
    # Flatten for image expansion; restore independent rows before the decoder.
    ids = input_ids.reshape(-1)
    pixels = multimodal.get("pixel_values")
    grid = multimodal.get("image_grid_thw")
    if (pixels is None) != (grid is None):
        raise ValueError("Kimi requires pixel_values and image_grid_thw together")
    if grid is not None:
        ids = compact_image_tokens(
            ids, grid, config.media_placeholder_token_id, config.vision_config.merge_kernel_size
        )
        pixels = pixels.to(device=device)
        grid = grid.to(device=device)
    elif (ids == config.media_placeholder_token_id).any():
        raise ValueError("Kimi image tokens without pixels")

    def shard_fused_inputs(_module: torch.nn.Module, args: tuple, kwargs: dict[str, Any]) -> tuple:
        from fsdp_turbo.distributed.context_parallel.batch import pad_tensor_to_group, split_tensor_to_group

        hidden = kwargs["inputs_embeds"]
        if hidden.size(0) != 1 or hidden.size(1) != input_ids.numel() or kwargs.get("cu_seqlens") is not None:
            raise ValueError("Kimi expanded sequence does not match padded sample rows")
        hidden = hidden.reshape(*input_ids.shape, hidden.size(-1))
        # Shard after image expansion. Local slicing leaves only local gradients
        # on replicated embeddings. FSDP averages them after the CP loss correction.
        if cp_group is not None:
            hidden = pad_tensor_to_group(hidden, cp_group, dim=1)
            hidden = split_tensor_to_group(hidden, cp_group, dim=1)
        kwargs["inputs_embeds"] = hidden
        # Kimi uses no RoPE. Right padding follows all valid queries, so it
        # cannot affect their causal attention and is excluded by the loss mask.
        kwargs["position_ids"] = None
        kwargs["attention_mask"] = None
        return args, kwargs

    if chunk_loss_size is not None:
        local_targets = targets
        if cp_group is None:
            # CP1 targets have no final prediction; align to the full hidden length.
            local_targets = F.pad(local_targets, (0, 1), value=-100)
        shard_handle = None
        try:
            if cp_group is not None or input_ids.size(0) > 1:
                shard_handle = inner.language_model.register_forward_pre_hook(shard_fused_inputs, with_kwargs=True)
            compact = ids.unsqueeze(0).to(device=device)
            result = model(
                input_ids=compact,
                attention_mask=torch.ones_like(compact),
                pixel_values=pixels,
                grid_thws=grid,
                use_cache=False,
                return_dict=True,
                local_chunk_loss_targets=local_targets.to(device=device),
                chunk_loss_size=chunk_loss_size,
                chunk_loss_grad_scale=chunk_loss_grad_scale,
            )
            if result.loss is None or result.loss.ndim != 0 or result.loss.dtype != torch.float32:
                raise RuntimeError("Kimi ChunkLoss must return a local FP32 scalar")
            return result.loss
        finally:
            if shard_handle is not None:
                shard_handle.remove()

    positions = torch.where(targets[0] != -100)[0]
    # A prompt-only shard must still traverse the head and participate in backward.
    if cp_group is not None and positions.numel() == 0:
        positions = targets.new_zeros(1)
    labels = targets[0].index_select(0, positions).to(device=device)
    positions = positions.to(device=device)

    def select_hidden(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        hidden = inputs[0]
        if hidden.shape[1] != (targets.shape[1] if cp_group is not None else input_ids.shape[1]):
            raise ValueError("Kimi visual feature expansion differs from the SFT token sequence")
        return (hidden.index_select(1, positions),)

    # Upstream projects every position to FP32 logits. Limit the projection itself, not just CE.
    handle = inner.language_model.lm_head.register_forward_pre_hook(select_hidden)
    shard_handle = None
    try:
        if cp_group is not None:
            shard_handle = inner.language_model.register_forward_pre_hook(shard_fused_inputs, with_kwargs=True)
        compact = ids.unsqueeze(0).to(device=device)
        logits = model(
            input_ids=compact,
            attention_mask=torch.ones_like(compact),
            pixel_values=pixels,
            grid_thws=grid,
            use_cache=False,
            return_dict=True,
        ).logits
    finally:
        handle.remove()
        if shard_handle is not None:
            shard_handle.remove()
    losses = F.cross_entropy(logits[0].float(), labels, reduction="none")
    return losses.new_zeros(targets.shape).index_copy(1, positions, losses.unsqueeze(0))


def _select_offloaded_experts(model: torch.nn.Module, count: int) -> list[torch.nn.Module]:
    """Select the last MoE layers, whose gradients arrive first during backward."""
    if not count:
        return []
    experts = [
        layer.block_sparse_moe.experts
        for layer in model.language_model.model.layers
        if hasattr(getattr(layer, "block_sparse_moe", None), "experts")
    ]
    if not 0 < count <= len(experts):
        raise ValueError(f"Expected at most {len(experts)} offloaded MoE layers, got {count}")
    selected = experts[-count:]
    for module in selected:
        module._relax_offload_expert = True
    return selected


def build_kimi_turbo(args: Namespace, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    from relax.engine.sft.runtime import is_sft_mode

    parallel = config.distributed
    if not is_sft_mode(args) or args.micro_batch_size not in (1, 2):
        raise ValueError("Kimi requires SFT with microbatch size 1 or 2")
    if args.micro_batch_size == 2 and (not config.memory.chunk_loss or not args.calculate_per_token_loss):
        raise ValueError("Kimi MBS2 requires ChunkLoss and per-token normalization")
    if parallel.tensor_parallel_size != 1:
        raise ValueError("Kimi K3.1 Pro requires TP=1")
    cp = parallel.ulysses_parallel_size
    if cp > 1 and (config.model.dsa_implementation != "ascendc" or parallel.cp_plan.ulysses_function_patches):
        raise ValueError("Kimi Ulysses requires AscendC DSA and an empty ulysses_function_patches list")
    options = config.model
    if options.skip_weight_load or args.save_hf or args.save or args.load or getattr(options, "mtp_num_layers", 0):
        raise ValueError("Accuracy regression requires pretrained weights, no checkpoint I/O, no MTP")

    efsdp = parallel.expert_fully_shard_parallel_size
    if efsdp < 1:
        raise ValueError("Kimi expert_fully_shard_parallel_size must be positive")
    if efsdp > 1 and parallel.expert_parallel_size <= 1:
        raise ValueError("Kimi Expert FSDP requires expert_parallel_size > 1")
    if not hasattr(config.ops, "chunk_kda"):
        raise ValueError(
            "Kimi requires the patched FSDPTurbo checkout described in configs/turbo_config/kimi_k31_pro.md"
        )

    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.memory.recompute.recompute import register_replay_context
    from fsdp_turbo.models.kimi.kimi_k31_pro.adapter import (
        KimiK31ProTrainingModel,
        kimi_k31_pro_dsa_loss_replay_context,
    )
    from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig
    from fsdp_turbo.models.kimi.kimi_k31_pro.modeling_kimi_k31_pro import get_1d_sincos_pos_embed
    from fsdp_turbo.models.kimi.kimi_k31_pro.modeling_kimi_linear import KimiK31ProChunkedLMHead
    from fsdp_turbo.ops.registry import set_ops_backend_config
    from fsdp_turbo.utils.model import convert_model_dtype, set_attn_implementation

    from relax.backends.fsdp_turbo.model_utils import _apply_param_freeze
    from relax.utils.device import make_current_torch_device

    architecture = KimiK31ProConfig.from_pretrained(args.hf_checkpoint)
    text = architecture.text_config
    if not text.dsa_config or options.num_hidden_layers not in (None, text.num_hidden_layers):
        raise ValueError("Use a Kimi K3.1 Pro checkpoint with a matching KDA/DSA layer layout")
    # Native FSDP shards dimension 1 of both grouped expert matrices evenly.
    expert_width = getattr(text, "routed_expert_hidden_size", None) or text.hidden_size
    if efsdp > 1 and (expert_width % efsdp or text.moe_intermediate_size % efsdp):
        raise ValueError(f"Expert FSDP {efsdp} must divide both {expert_width} and {text.moe_intermediate_size}")
    for component in (architecture, text):
        component.__dict__.pop("quantization_config", None)
        component.use_cache = False
    set_attn_implementation(architecture, options.attn_implementation)
    text.dsa_config["implementation"] = options.dsa_implementation
    text.use_grouped_expert_matmul = getattr(options, "use_grouped_expert_matmul", True)
    text.skip_kda_recompute = getattr(options, "skip_kda_recompute", True)
    text.attn_res_implementation = getattr(options, "attn_res_implementation", "auto")
    set_ops_backend_config(config.ops)
    register_replay_context(kimi_k31_pro_dsa_loss_replay_context)
    with torch.device("meta"):
        model = KimiK31ProTrainingModel(architecture)
    if config.memory.chunk_loss:
        old_head = model.language_model.lm_head
        if old_head.bias is not None:
            raise ValueError("Kimi ChunkLoss requires a bias-free LM head")
        with torch.device("meta"):
            head = KimiK31ProChunkedLMHead(old_head.in_features, old_head.out_features, bias=False)
        head.weight = old_head.weight
        head.weight_grad_tile_mb = config.memory.weight_grad_tile_mb
        model.language_model.lm_head = head
        model._fsdp_turbo_preserve_loss_dtype = True
        model._relax_kimi_chunk_loss_size = config.memory.chunk_loss_size
    model.tie_weights()
    convert_model_dtype(model, dtype)
    _apply_param_freeze(model, args)
    if any(p.requires_grad for name, p in model.named_parameters() if ".self_attn.indexer." in name):
        raise ValueError("Kimi CE-only SFT requires freezing the DSA indexer")
    count = config.relax_performance.kimi_offload_expert_layers
    if count and (
        parallel.fsdp_plan.cpu_offload
        or parallel.fsdp_plan.fsdp_implementation != "native"
        or efsdp <= 1
        or config.optimizer.optimizer_type != "AdamWSwap"
    ):
        raise ValueError("Partial expert offload requires native Expert FSDP, AdamWSwap and cpu_offload=false")
    assert count == 0 and parallel.ep_plan.fixed_router is False and options.skip_weight_load is False
    offloaded = _select_offloaded_experts(model, count)
    turbo = FSDPTurbo(config=config, model=model)
    if any(not getattr(m, "_relax_expert_offload_applied", False) for m in offloaded):
        raise RuntimeError("Apply the Kimi partial Expert FSDP offload patch to FSDPTurbo")
    if cp > 1:
        from fsdp_turbo.distributed.context_parallel.ulysses.kda import get_ulysses_kda_forward
        from fsdp_turbo.distributed.context_parallel.ulysses.utils import get_ulysses_context

        group, _, size = get_ulysses_context()
        if size != cp or text.linear_attn_config["num_heads"] % cp:
            raise ValueError("Kimi CP group size must match the configuration and divide the KDA heads")
        for layer in turbo.model.language_model.model.layers:
            attn = layer.self_attn
            if layer.is_linear_attn:
                attn.forward = MethodType(get_ulysses_kda_forward(type(attn).forward, group), attn)
            else:
                if not hasattr(attn, "ulysses_group"):
                    raise RuntimeError("Apply the Kimi FSDPTurbo CP patch before enabling Ulysses")
                attn.ulysses_group = group
    if config.relax_performance.use_packing:
        from .kimi_packed_sft import install_document_attention
        install_document_attention(turbo.model)
    from .sft_options import SFTModelOptions, set_sft_model_options
    set_sft_model_options(turbo.model, SFTModelOptions(enable_hf_checkpointing=False))
    device = make_current_torch_device()
    turbo.model.to_empty(device="cpu" if parallel.fsdp_plan.cpu_offload else device)
    # Materialize selected DTensor shards on CPU before loading any weights.
    for experts in offloaded:
        experts.to_empty(device="cpu")
    if offloaded:
        from relax.utils.logging_utils import get_logger

        shards = [param.to_local() for module in offloaded for param in module.parameters()]
        if not shards or not all(shard.is_cpu for shard in shards):
            raise RuntimeError("Kimi expert placement does not match the selected CPU offload policy")
        size = sum(shard.numel() * shard.element_size() for shard in shards)
        get_logger(__name__).info(f"Kimi expert offload: {count} layers, {size / 2**30:.2f} GiB parameters per rank")
    # to_empty discards this non-persistent vision buffer. It is not in the HF index.
    pos = turbo.model.vision_tower.patch_embed.pos_emb
    pos.time_weight = (
        torch.from_numpy(get_1d_sincos_pos_embed(pos.dim, pos.num_frames)).float().unsqueeze(1).to(device)
    )
    from relax.utils.logging_utils import get_logger

    from relax.backends.fsdp_turbo.kimi_k31_weights import load_kimi_shards
    import torch.distributed as dist
    from relax.utils.logging_utils import get_logger
    _probe_collectives()
    if dist.get_rank()==0:
        get_logger(__name__).info("V19 loading pretrained shards fixed_router=False offload=%s",count)
        if config.memory.chunk_loss:
            get_logger(__name__).info(
                "V30 ChunkLoss chunk_loss_size=%s weight_grad_tile_mb=%s (pre-scale per-token CE gradients)",
                config.memory.chunk_loss_size, config.memory.weight_grad_tile_mb,
            )
    assert text.num_hidden_layers == 93 and text.num_experts == 896
    load_kimi_shards(turbo.model, args.hf_checkpoint)
    torch.npu.synchronize()
    if dist.get_rank()==0:
        get_logger(__name__).info("V19 rank0 loaded all pretrained shards fixed_router=False")
    turbo.model._relax_kimi_sft = True
    return turbo


def _probe_collectives():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    assert dist.get_world_size() == 1024
    mesh = init_device_mesh("npu", (512, 2), mesh_dim_names=("probe_side", "probe_pair"))
    side, pair = mesh.get_group("probe_side"), mesh.get_group("probe_pair")
    ag, rs, ar = dist.all_gather_single, dist.reduce_scatter_single, dist.all_reduce
    checked = set()
    def world(x, group):
        if x.device.type != "npu" or dist.get_world_size(group) != 1024:
            return False
        if group is not None and group not in checked:
            assert list(dist.get_process_group_ranks(group)) == list(range(1024))
            checked.add(group)
        return True

    def gather(output_tensor, input_tensor, group=None, async_op=False):
        if not world(input_tensor, group):
            return ag(output_tensor, input_tensor, group=group, async_op=async_op)
        buf = input_tensor.new_empty((2 * input_tensor.numel(),))
        ag(buf, input_tensor.view(-1), group=pair)
        return ag(output_tensor.view(-1), buf, group=side, async_op=async_op)

    def scatter(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if not world(input, group):
            return rs(output, input, op=op, group=group, async_op=async_op)
        buf = output.new_empty((2 * output.numel(),))
        rs(buf, input.view(-1), op=op, group=side)
        return rs(output.view(-1), buf, op=op, group=pair, async_op=async_op)

    def reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if not world(tensor, group):
            return ar(tensor, op=op, group=group, async_op=async_op)
        ar(tensor, op=op, group=side)
        return ar(tensor, op=op, group=pair, async_op=async_op)

    dist.all_gather_single = gather
    dist.reduce_scatter_single = scatter
    dist.all_reduce = reduce
