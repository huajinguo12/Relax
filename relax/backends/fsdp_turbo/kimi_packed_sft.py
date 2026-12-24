# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Kimi packed SFT with independent document CP attention and shared MoE/CE."""
from functools import wraps

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .packed_sft import DocumentLayout
from .kimi_k31 import compact_image_tokens


def install_document_attention(model):
    # FSDP surrounds decoder layers; only the attention computation is split.
    # The immutable local lengths travel through checkpoint kwargs, so replay
    # follows exactly the same document boundaries as the original forward.
    for layer in model.language_model.model.layers:
        attention = layer.self_attn
        attention.forward = document_attention(attention.forward)


def document_attention(forward):
    @wraps(forward)
    def packed_forward(hidden_states, *args, **kwargs):
        boundaries = kwargs.get("cu_seqlens")
        if not isinstance(boundaries, tuple):
            return forward(hidden_states, *args, **kwargs)
        if sum(boundaries) != hidden_states.shape[1]:
            raise ValueError("Packed Kimi document boundaries must cover the local shard")
        kwargs = dict(kwargs)
        kwargs["cu_seqlens"] = None
        kwargs["attention_mask"] = None
        if "position_ids" in kwargs:
            kwargs["position_ids"] = None
        result = [forward(doc.contiguous(), *args, **kwargs)
                  for doc in hidden_states.split(boundaries, dim=1)]
        return torch.cat(result, dim=1)
    return packed_forward


def kimi_packed_loss(model, data, indices, device, per_token_loss, step_count):
    from .model_utils import _collate_multimodal_inputs, _supervised_mask, _ulysses_cp_context
    from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward

    if not per_token_loss or not step_count:
        raise ValueError("Kimi packing requires whole-step supervised-token normalization")
    inner = model.model
    group, rank, cp = _ulysses_cp_context()
    lengths = tuple(int(data["total_lengths"][i]) for i in indices)
    layout = DocumentLayout(lengths, cp, rank, 1)
    if sum(layout.local_lengths) > 8192:
        raise ValueError("Kimi packed microbatch exceeds 8192 CP-local positions")
    compact_docs, targets, compact_lengths = [], [], []
    multimodal = data.get("multimodal_train_inputs") or []
    config = inner.config
    for index, length in zip(indices, lengths):
        ids = data["tokens"][index][:length].reshape(-1).cpu()
        if ids.numel() != length:
            raise ValueError("Kimi input length differs from scheduler metadata")
        mask = data["loss_masks"][index]
        if not ((mask == 0) | (mask == 1)).all().item():
            raise ValueError("Kimi ChunkLoss expects binary supervised masks")
        target = torch.full_like(ids, -100)
        target[:-1] = ids[1:].masked_fill(_supervised_mask(mask, length, ids.device) == 0, -100)
        targets.append(target)
        mm = multimodal[index] if multimodal else None
        grid = None if mm is None else mm.get("image_grid_thw")
        if grid is not None:
            ids = compact_image_tokens(ids, torch.as_tensor(grid).cpu(), config.media_placeholder_token_id,
                                       config.vision_config.merge_kernel_size)
        elif (ids == config.media_placeholder_token_id).any():
            raise ValueError("Kimi image token without image grid")
        compact_docs.append(ids)
        compact_lengths.append(ids.numel())

    mm = _collate_multimodal_inputs(multimodal if multimodal else None, indices, device)
    compact = torch.cat(compact_docs).unsqueeze(0).to(device)
    offsets = torch.tensor([0] + compact_lengths, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    local_targets = layout.shard(torch.cat(targets).unsqueeze(0), fill=-100).to(device)

    def shard_embeddings(_module, args, kwargs):
        hidden = kwargs["inputs_embeds"]
        if hidden.shape[:2] != (1, sum(lengths)):
            raise ValueError("Expanded visual/text tokens differ from packing metadata")
        kwargs["inputs_embeds"] = layout.shard(hidden)
        kwargs["cu_seqlens"] = layout.local_lengths
        kwargs["attention_mask"] = None
        kwargs["position_ids"] = None
        return args, kwargs

    handle = inner.language_model.register_forward_pre_hook(shard_embeddings, with_kwargs=True)
    try:
        result = model(input_ids=compact, attention_mask=torch.ones_like(compact),
                       pixel_values=mm.get("pixel_values"), grid_thws=mm.get("image_grid_thw"),
                       cu_seqlens=offsets, use_cache=False, return_dict=True,
                       local_chunk_loss_targets=local_targets,
                       chunk_loss_size=inner._relax_kimi_chunk_loss_size,
                       chunk_loss_grad_scale=cp / float(step_count))
        local_sum = result.loss
    finally:
        handle.remove()
    count = local_targets.ne(-100).sum().to(dtype=torch.float32)
    if cp > 1:
        local_sum = cp_all_reduce_forward_backward(local_sum, group)
        dist.all_reduce(count, group=group)
    return local_sum / float(step_count), {
        "loss": float((local_sum / count.clamp_min(1)).detach()),
        "nll_sum": float(local_sum.detach()),
        "token_count": float(count.item()),
    }
