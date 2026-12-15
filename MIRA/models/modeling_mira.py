# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import contextlib
from dataclasses import dataclass
import math
from typing import Optional, Tuple, List, Union
import warnings

import torch
from torch import nn
import torch.nn.functional as F
from transformers import PreTrainedModel, Cache, DynamicCache, StaticCache
from transformers.activations import ACT2FN
from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask
from transformers.modeling_outputs import MoeModelOutputWithPast, MoeCausalLMOutputWithPast
from transformers.utils import logging, is_flash_attn_2_available, is_flash_attn_greater_or_equal_2_10

from .configuration_mira import MIRAConfig
from .ts_generation_mixin import MIRAGenerationMixin
from .utils_time_normalization import (
    apply_time_normalization,
    compute_time_norm_stats,
    normalize_time_for_ctrope,
)

logger = logging.get_logger(__name__)

BUILTIN_ODE_SOLVERS = ("rk4", "heun")


@dataclass
class MIRACausalLMOutputWithPast(MoeCausalLMOutputWithPast):
    quantile_predictions: Optional[torch.FloatTensor] = None
    scale_predictions: Optional[torch.FloatTensor] = None
    direct_predictions: Optional[torch.FloatTensor] = None
    ode_ctx_hidden: Optional[torch.FloatTensor] = None
    ode_ctx_times: Optional[torch.FloatTensor] = None
    ode_ctx_cal: Optional[torch.FloatTensor] = None


def _zero_linear(layer: nn.Linear, bias_fill: float = 0.0) -> None:
    if nn.utils.parametrize.is_parametrized(layer, "weight"):
        w = layer.parametrizations.weight.original
        if not w.is_meta:
            w.data.zero_()
    elif not layer.weight.is_meta:
        layer.weight.data.zero_()
    if layer.bias is not None and not layer.bias.is_meta:
        layer.bias.data.fill_(bias_fill)


def _mark_zero_init(layer: nn.Linear, bias_fill: float = 0.0) -> nn.Linear:
    layer._skip_default_init = True
    layer._mira_zero_init = True
    layer._mira_bias_init = float(bias_fill)
    _zero_linear(layer, bias_fill=bias_fill)
    return layer


def _fp_linear(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    weight = layer.weight.to(dtype=x.dtype)
    bias = layer.bias.to(dtype=x.dtype) if layer.bias is not None else None
    return F.linear(x, weight, bias)


def _extract_last_valid_time(
    time_values: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return `[B, 1]` tensor of the last valid timestamp per batch row."""
    B, L = time_values.shape
    if attention_mask is not None and attention_mask.dim() == 2 and attention_mask.shape[1] >= L:
        cur_mask = attention_mask[:, :L].to(device=time_values.device)
        pos_idx = torch.arange(L, device=time_values.device).unsqueeze(0).expand(B, -1)
        masked_pos = torch.where(cur_mask > 0, pos_idx, torch.zeros_like(pos_idx))
        last_idx = masked_pos.max(dim=1).values
        b_idx = torch.arange(B, device=time_values.device)
        return time_values[b_idx, last_idx].unsqueeze(1)
    return time_values[:, -1:]

#     from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa
except:
    pass

try:
    from torchdiffeq import odeint_adjoint as odeint
    is_torchdiffeq_available = True
except ImportError:
    logger.info("torchdiffeq not found. Terminal ODE module will not be usable. Please install it: pip install torchdiffeq")
    odeint = lambda *args, **kwargs: (_ for _ in ()).throw(NotImplementedError("torchdiffeq is not installed."))
    is_torchdiffeq_available = False


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


def load_balancing_loss_func(
        gate_logits: Union[torch.Tensor, Tuple[torch.Tensor], List[torch.Tensor]],
        top_k: int,
        num_experts: int = None,
        attention_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if gate_logits is None or not isinstance(gate_logits, (tuple, list)) or gate_logits[0] is None:
        return 0.0

    compute_device = gate_logits[0].device
    concatenated_gate_logits = torch.cat([layer_gate.to(compute_device) for layer_gate in gate_logits], dim=0)

    routing_weights = torch.nn.functional.softmax(concatenated_gate_logits, dim=-1)

    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)

    expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)

    if attention_mask is None:
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)

        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_gate_logits.shape[0] // (batch_size * sequence_length)

        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )

        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        ).clamp(min=1.0)

        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )

        router_prob_per_expert = torch.sum(routing_weights * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        ).clamp(min=1.0)

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(dim=0))

    return overall_loss * num_experts


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# Causal continuous-time feature encoder (multi-scale Fourier dt, local timescale, and velocity).
class CausalTimeFeatureEncoder(nn.Module):

    def __init__(self, config: MIRAConfig):
        super().__init__()
        self.config = config
        self.input_size = config.input_size
        self.time_feature_dim = getattr(config, "time_feature_dim", 64)
        self.num_freqs = getattr(config, "time_feature_num_freqs", 16)
        self.use_velocity = getattr(config, "use_input_velocity_feature", True)
        self.velocity_clip = float(getattr(config, "time_velocity_clip", 10.0))

        self.fourier_freqs = nn.Parameter(torch.empty(self.num_freqs))
        self._init_fourier_freqs()

        raw_dim = 3 + 2 * self.num_freqs + (2 * self.input_size if self.use_velocity else 0)
        self.in_proj = nn.Linear(raw_dim, self.time_feature_dim)
        self.act_fn = ACT2FN[config.hidden_act]
        self.out_proj = nn.Linear(self.time_feature_dim, self.time_feature_dim)
        self.use_local_timescale = bool(getattr(config, "use_local_timescale", False))
        self.local_timescale_window = int(getattr(config, "local_timescale_window", 16))
        if self.use_local_timescale:
            self.local_scale_proj = _mark_zero_init(
                nn.Linear(2, self.time_feature_dim, bias=False), bias_fill=0.0
            )
        else:
            self.local_scale_proj = None
        self.norm = MIRARMSNorm(self.time_feature_dim, eps=config.rms_norm_eps)

    def _init_fourier_freqs(self):
        if self.fourier_freqs.is_meta:
            return
        device = self.fourier_freqs.device
        dtype = self.fourier_freqs.dtype
        if self.num_freqs == 1:
            freqs = torch.tensor([1.0], device=device, dtype=torch.float32)
        else:
            freqs = torch.exp(
                torch.linspace(math.log(0.1), math.log(10.0), self.num_freqs, device=device, dtype=torch.float32)
            )
        self.fourier_freqs.data.copy_(freqs.to(dtype=dtype))

    def _mira_init_weights(self):
        self._init_fourier_freqs()

    def forward(
        self,
        time_values: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_time_values: Optional[torch.Tensor] = None,
        prev_input_ids: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if time_values.dim() == 1:
            time_values = time_values.unsqueeze(1)
        B, L = time_values.shape
        device = time_values.device
        t = time_values.to(device=device, dtype=torch.float32)

        if attention_mask is not None and attention_mask.dim() == 2:
            cur_mask = attention_mask[:, -L:] if attention_mask.shape[1] >= L else attention_mask
            cur_valid = cur_mask.to(device=device) != 0
        else:
            cur_valid = torch.ones((B, L), dtype=torch.bool, device=device)

        if past_time_values is not None and past_time_values.shape[1] > 0:
            past_t = past_time_values.to(device=device, dtype=torch.float32)
            past_len = past_t.shape[1]
            if attention_mask is not None and attention_mask.dim() == 2 and attention_mask.shape[1] >= past_len + L:
                past_mask = attention_mask[:, :past_len].to(device=device) != 0
                has_past_valid = past_mask.any(dim=1, keepdim=True)
                pos_idx = torch.arange(past_len, device=device).unsqueeze(0).expand(B, -1)
                masked_pos = torch.where(past_mask, pos_idx, torch.zeros_like(pos_idx))
                last_past_idx = masked_pos.max(dim=1).values
                b_idx = torch.arange(B, device=device)
                prev_t0 = past_t[b_idx, last_past_idx].unsqueeze(1)
            else:
                has_past_valid = torch.ones((B, 1), dtype=torch.bool, device=device)
                prev_t0 = past_t[:, -1:]
        else:
            has_past_valid = torch.zeros((B, 1), dtype=torch.bool, device=device)
            prev_t0 = t[:, :1]

        if L > 1:
            prev_t = torch.cat([prev_t0, t[:, :-1]], dim=1)
            prev_valid = torch.cat([has_past_valid, cur_valid[:, :-1]], dim=1)
        else:
            prev_t = prev_t0
            prev_valid = has_past_valid

        pair_valid = cur_valid & prev_valid
        dt = (t - prev_t).clamp(min=0.0)
        dt = torch.where(pair_valid, dt, torch.zeros_like(dt))

        dt_feat = dt.clamp(max=100.0)
        log_dt = torch.log1p(dt)
        frac_dt = dt / (1.0 + dt)

        freqs = self.fourier_freqs.to(device=device, dtype=torch.float32)
        angles = log_dt.unsqueeze(-1) * freqs.view(1, 1, -1)
        feat_list = [
            dt_feat.unsqueeze(-1),
            log_dt.unsqueeze(-1),
            frac_dt.unsqueeze(-1),
            torch.sin(angles),
            torch.cos(angles),
        ]

        if self.use_velocity:
            if input_ids is not None:
                x = input_ids.to(device=device, dtype=torch.float32)
                if x.dim() == 2:
                    x = x.unsqueeze(-1)
                if prev_input_ids is not None:
                    px0 = prev_input_ids.to(device=device, dtype=torch.float32)
                    if px0.dim() == 2:
                        if px0.shape[1] == self.input_size:
                            px0 = px0.unsqueeze(1)
                        else:
                            px0 = px0[:, -1:].unsqueeze(-1)
                    elif px0.dim() == 3 and px0.shape[1] > 1:
                        px0 = px0[:, -1:, :]
                    has_prev_x = has_past_valid
                else:
                    px0 = x[:, :1, :]
                    has_prev_x = torch.zeros((B, 1), dtype=torch.bool, device=device)

                if L > 1:
                    prev_x = torch.cat([px0, x[:, :-1, :]], dim=1)
                    x_pair_valid = cur_valid & torch.cat([has_prev_x, cur_valid[:, :-1]], dim=1)
                else:
                    prev_x = px0
                    x_pair_valid = cur_valid & has_prev_x

                dx = torch.where(x_pair_valid.unsqueeze(-1), x - prev_x, torch.zeros_like(x))
                vel = torch.clamp(dx / (dt.unsqueeze(-1) + 1e-4), min=-self.velocity_clip, max=self.velocity_clip)
                vel = torch.where(x_pair_valid.unsqueeze(-1), vel, torch.zeros_like(vel))
                feat_list.extend([dx, vel])
            else:
                zeros_vel = torch.zeros((B, L, 2 * self.input_size), device=device, dtype=torch.float32)
                feat_list.append(zeros_vel)

        raw_feats = torch.cat(feat_list, dim=-1)
        out_dtype = dtype if dtype is not None else self.in_proj.weight.dtype
        h = self.act_fn(_fp_linear(self.in_proj, raw_feats))
        h = _fp_linear(self.out_proj, h)
        if self.local_scale_proj is not None:
            W = max(2, self.local_timescale_window)
            if past_time_values is not None and past_time_values.shape[1] > 0:
                full_t = torch.cat([past_time_values.to(device=device, dtype=torch.float32), t], dim=1)
                if attention_mask is not None and attention_mask.dim() == 2 and attention_mask.shape[1] >= full_t.shape[1]:
                    full_valid = attention_mask[:, -full_t.shape[1]:].to(device=device) != 0
                else:
                    full_valid = torch.cat([torch.ones_like(past_t, dtype=torch.bool), cur_valid], dim=1)
            else:
                full_t = t
                full_valid = cur_valid
            zeros_b1 = torch.zeros((B, 1), dtype=torch.bool, device=device)
            full_prev_t = torch.cat([full_t[:, :1], full_t[:, :-1]], dim=1) if full_t.shape[1] > 1 else full_t
            full_prev_valid = torch.cat([zeros_b1, full_valid[:, :-1]], dim=1) if full_t.shape[1] > 1 else zeros_b1
            full_pair_valid = full_valid & full_prev_valid
            full_dt = torch.where(full_pair_valid, (full_t - full_prev_t).clamp(min=0.0), torch.zeros_like(full_t))
            win_dt = F.pad(full_dt, (W - 1, 0), value=0.0).unfold(1, W, 1)[:, -L:, :]
            win_v = F.pad(full_pair_valid.to(torch.float32), (W - 1, 0), value=0.0).unfold(1, W, 1)[:, -L:, :]
            cnt = win_v.sum(dim=-1)
            local_dt = torch.where(cnt > 0, (win_dt * win_v).sum(dim=-1) / cnt.clamp(min=1.0), dt)
            local_ratio = torch.log1p(dt / local_dt.clamp(min=1e-4)) - math.log(2.0)
            log_local = torch.log1p(local_dt)
            local_feats = torch.stack([local_ratio, log_local], dim=-1) * pair_valid.unsqueeze(-1).to(torch.float32)
            h = h + _fp_linear(self.local_scale_proj, local_feats)
        h = self.norm(h).to(dtype=out_dtype)
        h = h * cur_valid.unsqueeze(-1).to(dtype=out_dtype)
        return h


class MIRAInputEmbedding(nn.Module):

    def __init__(self, config: MIRAConfig):
        super().__init__()
        self.config = config
        self.input_size = config.input_size
        self.hidden_size = config.hidden_size
        self.emb_layer = nn.Linear(self.input_size, self.hidden_size, bias=False)
        self.gate_layer = nn.Linear(self.input_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

        self.use_input_time_features = getattr(config, "use_input_time_features", False)
        if self.use_input_time_features:
            time_feature_dim = getattr(config, "time_feature_dim", 64)
            self.time_film_proj = _mark_zero_init(
                nn.Linear(time_feature_dim, 2 * self.hidden_size, bias=True),
                bias_fill=0.0,
            )
        else:
            self.time_film_proj = None

        self.use_additive_time_token = getattr(config, "use_additive_time_token", False)
        if self.use_additive_time_token:
            time_feature_dim = getattr(config, "time_feature_dim", 64)
            self.time_add_proj = _mark_zero_init(
                nn.Linear(time_feature_dim, self.hidden_size, bias=False),
                bias_fill=0.0,
            )
        else:
            self.time_add_proj = None

    def _film_shift_scale(self) -> torch.Tensor:
        weight = self.emb_layer.weight
        ones = torch.ones(1, self.input_size, device=weight.device, dtype=weight.dtype)
        ref = self.act_fn(self.gate_layer(ones)) * self.emb_layer(ones)
        return ref.detach().float().pow(2).mean().sqrt().clamp_min(1e-8).to(dtype=weight.dtype)

    def forward(self, x, time_features: Optional[torch.Tensor] = None):
        emb = self.act_fn(self.gate_layer(x)) * self.emb_layer(x)
        if self.time_film_proj is not None and time_features is not None:
            film = self.time_film_proj(time_features.to(dtype=emb.dtype))
            gamma, beta = film.chunk(2, dim=-1)
            emb = (1.0 + gamma) * emb + beta * self._film_shift_scale().to(dtype=emb.dtype)
        if self.time_add_proj is not None and time_features is not None:
            emb = emb + self.time_add_proj(time_features.to(dtype=emb.dtype)) * self._film_shift_scale().to(dtype=emb.dtype)
        return emb


# Continuous-Time Rotary Positional Embedding (CT-RoPE) with learnable per-head frequency scales.
class ContinuousTimeRotaryEmbedding(nn.Module):

    def __init__(
        self,
        dim,
        base=10000.0,
        device=None,
        num_kv_heads: int = 1,
        learnable_freq: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.base = float(base)
        self.num_kv_heads = int(num_kv_heads)
        self.learnable_freq = bool(learnable_freq)

        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        if self.learnable_freq:
            self.log_freq_scale = nn.Parameter(torch.zeros(self.num_kv_heads, self.dim // 2, device=device))
        else:
            self.log_freq_scale = None

    def _mira_init_weights(self):
        if self.log_freq_scale is not None and not self.log_freq_scale.is_meta:
            self.log_freq_scale.data.zero_()

    def _compute_cos_sin(self, t: torch.Tensor, device: torch.device, dtype: torch.dtype):
        """Compute cos/sin embeddings based on time values t without GPU-CPU sync or hash collisions."""
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        t_fp32 = t.to(device=device, dtype=torch.float32)
        if self.log_freq_scale is not None:
            scale = torch.exp(self.log_freq_scale.to(device=device, dtype=torch.float32).clamp(-4.0, 4.0))
            eff_freq = inv_freq.unsqueeze(0) * scale
            freqs = torch.einsum("b s, h d -> b h s d", t_fp32, eff_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
        else:
            freqs = torch.einsum("b s, d -> b s d", t_fp32, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)
        cos = emb.cos().to(dtype)
        sin = emb.sin().to(dtype)
        return cos, sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        time_values: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ):
        """Apply CT-RoPE using normalized continuous time_values (GQA-compatible)."""
        batch_size, num_heads, seq_len, head_dim = q.shape
        num_kv_heads = k.shape[1]

        if head_dim != self.dim:
            raise ValueError(f"Input head dimension {head_dim} must match RoPE dimension {self.dim}")

        if cos is None or sin is None:
            if time_values.shape != (batch_size, seq_len):
                raise ValueError(
                    f"time_values shape mismatch. Expected BxL = ({batch_size}, {seq_len}), got {time_values.shape}"
                )
            cos, sin = self._compute_cos_sin(time_values, q.device, q.dtype)

        if cos.shape[1] == 1:
            cos_q, sin_q = cos, sin
            cos_k, sin_k = cos, sin
        elif cos.shape[1] == num_kv_heads:
            cos_k, sin_k = cos, sin
            if num_heads != num_kv_heads:
                n_rep = num_heads // num_kv_heads
                cos_q = repeat_kv(cos, n_rep)
                sin_q = repeat_kv(sin, n_rep)
            else:
                cos_q, sin_q = cos, sin
        else:
            cos_q, sin_q = cos, sin
            cos_k, sin_k = cos, sin

        q_embed = (q * cos_q) + (rotate_half(q) * sin_q)
        k_embed = (k * cos_k) + (rotate_half(k) * sin_k)
        return q_embed, k_embed, cos, sin


class MIRARotaryEmbedding(torch.nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=torch.int64).type_as(self.inv_freq)

        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


class MIRARMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def _mira_init_weights(self):
        if not self.weight.is_meta:
            self.weight.data.fill_(1.0)

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class MIRATemporalBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class MIRAMLP(MIRATemporalBlock):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str):
        super().__init__(hidden_size, intermediate_size, hidden_act)

    def forward(
            self,
            hidden_state,
            time_features: Optional[torch.Tensor] = None,
            loop_step: Optional[int] = None,
    ):
        return super().forward(hidden_state), None


# Time-conditioned Mixture-of-Experts FFN with shared expert and optional loop-step router bias.
class MIRASparseExpertsLayer(nn.Module):
    def __init__(self, config, is_looped: bool = False):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.norm_topk_prob = False

        moe_intermediate_size = self.config.intermediate_size // self.top_k

        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.use_time_conditioned_router = getattr(config, "use_time_conditioned_router", False)
        if self.use_time_conditioned_router:
            time_feature_dim = getattr(config, "time_feature_dim", 64)
            self.time_router_proj = _mark_zero_init(
                nn.Linear(time_feature_dim, config.num_experts, bias=False),
                bias_fill=0.0,
            )
        else:
            self.time_router_proj = None

        num_loop_steps = int(getattr(config, "num_loop_steps", 1))
        loop_use_router_embed = bool(getattr(config, "loop_use_router_embed", True))
        if is_looped and num_loop_steps > 1 and loop_use_router_embed:
            self.loop_router_bias = nn.Parameter(torch.zeros(num_loop_steps, config.num_experts))
        else:
            self.loop_router_bias = None

        self.experts = nn.ModuleList(
            [MIRATemporalBlock(
                hidden_size=self.config.hidden_size,
                intermediate_size=moe_intermediate_size,
                hidden_act=self.config.hidden_act,
            ) for _ in range(self.num_experts)]
        )

        self.shared_expert = MIRATemporalBlock(
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            hidden_act=self.config.hidden_act,
        )
        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

    def _mira_init_weights(self):
        if self.loop_router_bias is not None and not self.loop_router_bias.is_meta:
            self.loop_router_bias.data.zero_()

    def forward(
            self,
            hidden_states: torch.Tensor,
            time_features: Optional[torch.Tensor] = None,
            loop_step: Optional[int] = None,
    ):
        """ """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate(hidden_states)
        if self.time_router_proj is not None and time_features is not None:
            tf_flat = time_features.reshape(-1, time_features.shape[-1]).to(dtype=hidden_states.dtype)
            router_logits = router_logits + self.time_router_proj(tf_flat)
        if self.loop_router_bias is not None and loop_step is not None:
            step_idx = min(max(int(loop_step), 0), self.loop_router_bias.shape[0] - 1)
            router_logits = router_logits + self.loop_router_bias[step_idx].to(dtype=router_logits.dtype)

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )

        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])

            current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]

            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))

        shared_expert_output = self.shared_expert(hidden_states)
        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output

        final_hidden_states = final_hidden_states + shared_expert_output

        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits


class MIRAAttention(nn.Module):

    def __init__(self, config: MIRAConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        if getattr(config, "time_aware_rotary", True):
            self.rotary_emb = ContinuousTimeRotaryEmbedding(
                self.head_dim,
                base=self.rope_theta,
                num_kv_heads=self.num_key_value_heads,
                learnable_freq=getattr(config, "learnable_ctrope_freq", False),
            )
        else:
            self.rotary_emb = MIRARotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )

        self.use_time_decay_bias = getattr(config, "use_time_decay_bias", False)
        if self.use_time_decay_bias:
            self.time_decay_raw_slope = nn.Parameter(torch.empty(self.num_heads))
            self.time_decay_gate = nn.Parameter(torch.zeros(self.num_heads))
            self._init_time_decay_params()
        else:
            self.time_decay_raw_slope = None
            self.time_decay_gate = None

    def _init_time_decay_params(self):
        if self.time_decay_raw_slope is not None and not self.time_decay_raw_slope.is_meta:
            device = self.time_decay_raw_slope.device
            dtype = self.time_decay_raw_slope.dtype
            if self.num_heads == 1:
                slopes = torch.tensor([0.1], device=device, dtype=torch.float32)
            else:
                slopes = torch.exp(
                    torch.linspace(math.log(0.05), math.log(0.5), self.num_heads, device=device, dtype=torch.float32)
                )
            raw = torch.log(torch.expm1(slopes))
            self.time_decay_raw_slope.data.copy_(raw.to(dtype=dtype))
        if self.time_decay_gate is not None and not self.time_decay_gate.is_meta:
            self.time_decay_gate.data.zero_()

    def _mira_init_weights(self):
        self._init_time_decay_params()

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            time_values: Optional[torch.Tensor] = None,
            key_time_values: Optional[torch.Tensor] = None,
            cache_layer_idx: Optional[int] = None,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        effective_layer_idx = self.layer_idx if cache_layer_idx is None else cache_layer_idx
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if effective_layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                    "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                    "with a layer index."
                )
            if hasattr(past_key_value, "get_usable_length"):
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, effective_layer_idx)
            else:
                kv_seq_len += past_key_value.get_seq_length(effective_layer_idx)

        if isinstance(self.rotary_emb, ContinuousTimeRotaryEmbedding):
            if time_values is None:
                raise ValueError("`time_values` must be provided when using CT-RoPE.")
            if past_key_value is not None:
                time_values_for_rope = time_values[:, -q_len:] if time_values.shape[1] >= q_len else time_values
            else:
                time_values_for_rope = time_values
            query_states, key_states, cos, sin = self.rotary_emb(query_states, key_states, time_values_for_rope)

        elif isinstance(self.rotary_emb, MIRARotaryEmbedding):
            if position_ids is None:
                raise ValueError("`position_ids` must be provided for standard RoPE.")
            cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
        else:
            raise TypeError("Unsupported rotary embedding type.")


        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(
                key_states, value_states, effective_layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if self.use_time_decay_bias and time_values is not None:
            q_times = time_values[:, -q_len:] if time_values.shape[1] >= q_len else time_values
            k_times = key_time_values if key_time_values is not None else time_values
            if k_times.shape[1] > kv_seq_len:
                k_times = k_times[:, -kv_seq_len:]
            if q_times.shape[1] == q_len and k_times.shape[1] == kv_seq_len:
                dt_qk = (
                    q_times.to(device=attn_weights.device, dtype=torch.float32).unsqueeze(-1)
                    - k_times.to(device=attn_weights.device, dtype=torch.float32).unsqueeze(-2)
                ).clamp(min=0.0)
                eff_slope = (
                    F.softplus(self.time_decay_raw_slope.to(device=attn_weights.device, dtype=torch.float32))
                    * torch.tanh(self.time_decay_gate.to(device=attn_weights.device, dtype=torch.float32))
                )
                time_bias = -eff_slope.view(1, self.num_heads, 1, 1) * torch.log1p(dt_qk).unsqueeze(1)
                attn_weights = attn_weights + time_bias.to(dtype=attn_weights.dtype)
            else:
                logger.warning_once(
                    f"Skipping time-decay attention bias due to timestamp length mismatch: "
                    f"q_times={q_times.shape}, k_times={k_times.shape}, expected q_len={q_len}, kv_seq_len={kv_seq_len}."
                )

        if attention_mask is not None:
            expected_mask_shape_part = (bsz, 1, q_len, kv_seq_len)
            if attention_mask.shape != expected_mask_shape_part:
                if attention_mask.shape[-1] >= kv_seq_len:
                    attention_mask_sliced = attention_mask[:, :, -q_len:, :kv_seq_len]
                    if attention_mask_sliced.shape == expected_mask_shape_part:
                        attention_mask = attention_mask_sliced
                    else:
                        raise ValueError(f"Attention mask shape error. Expected sliceable to {expected_mask_shape_part}, got {attention_mask.shape}")
                else:
                    raise ValueError(f"Attention mask shape error. Expected {expected_mask_shape_part}, got {attention_mask.shape}")

            attn_weights = attn_weights + attention_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class MIRAFlashAttention2(MIRAAttention):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.LongTensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            time_values: Optional[torch.Tensor] = None,
            cache_layer_idx: Optional[int] = None,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if isinstance(past_key_value, StaticCache):
            raise ValueError(
                "`static` cache implementation is not compatible with `attn_implementation==flash_attention_2` "
                "make sure to use `sdpa` in the mean time, and open an issue at https://github.com/huggingface/transformers"
            )

        output_attentions = False

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        effective_layer_idx = self.layer_idx if cache_layer_idx is None else cache_layer_idx
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if effective_layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                    "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                    "with a layer index."
                )
            if hasattr(past_key_value, "get_usable_length"):
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, effective_layer_idx)
            else:
                kv_seq_len += past_key_value.get_seq_length(effective_layer_idx)
        rotary_seq_len = max(kv_seq_len, position_ids[:, -1].max().item()) + 1
        cos, sin = self.rotary_emb(value_states, seq_len=rotary_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, effective_layer_idx, cache_kwargs
            )

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        dropout_rate = self.attention_dropout if self.training else 0.0


        input_dtype = query_states.dtype
        if input_dtype == torch.float32:

            if torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            elif hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        attn_output = self._flash_attention_forward(
            query_states, key_states, value_states, attention_mask, q_len, dropout=dropout_rate
        )

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

    def _flash_attention_forward(
            self, query_states, key_states, value_states, attention_mask, query_length, dropout=0.0, softmax_scale=None
    ):
        if not self._flash_attn_uses_top_left_mask:
            causal = self.is_causal
        else:
            causal = self.is_causal and query_length != 1

        origin_dtype = query_states.dtype
        if origin_dtype not in [torch.bfloat16, torch.float16]:
            query_states = query_states.to(dtype=torch.bfloat16)
            key_states = key_states.to(dtype=torch.bfloat16)
            value_states = value_states.to(dtype=torch.bfloat16)

        attn_output = flash_attn_func(
            query_states,
            key_states,
            value_states,
            dropout,
            softmax_scale=softmax_scale,
            causal=causal
        )
        if origin_dtype not in [torch.bfloat16, torch.float16]:
            return attn_output.to(origin_dtype)
        else:
            return attn_output

    def _upad_input(self, query_layer, key_layer, value_layer, attention_mask, query_length):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(attention_mask)
        batch_size, kv_seq_len, num_key_value_heads, head_dim = key_layer.shape

        key_layer = index_first_axis(
            key_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        value_layer = index_first_axis(
            value_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        if query_length == kv_seq_len:
            query_layer = index_first_axis(
                query_layer.reshape(batch_size * kv_seq_len, self.num_heads, head_dim), indices_k
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k
        elif query_length == 1:
            max_seqlen_in_batch_q = 1
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=query_layer.device
            )
            indices_q = cu_seqlens_q[:-1]
            query_layer = query_layer.squeeze(1)
        else:
            attention_mask = attention_mask[:, -query_length:]
            query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q = unpad_input(query_layer, attention_mask)

        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )


TIME_MOE_ATTENTION_CLASSES = {
    "eager": MIRAAttention,
    'flash_attention_2': MIRAFlashAttention2,
}


class MIRADecoderLayer(nn.Module):
    def __init__(self, config: MIRAConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx

        self.self_attn = TIME_MOE_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)

        num_loop_steps = int(getattr(config, "num_loop_steps", 1))
        if hasattr(config, "get_loop_layer_range"):
            loop_start, loop_end = config.get_loop_layer_range()
        else:
            n_layers = config.num_hidden_layers
            loop_start = n_layers // 3 if n_layers >= 3 else 0
            loop_end = (n_layers - n_layers // 3) if n_layers >= 3 else n_layers
        self.is_looped_layer = (num_loop_steps > 1) and (loop_start <= layer_idx < loop_end)

        if self.config.use_dense:
            self.ffn_layer = MIRAMLP(
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.intermediate_size,
                hidden_act=self.config.hidden_act,
            )
        else:
            self.ffn_layer = MIRASparseExpertsLayer(config, is_looped=self.is_looped_layer)
        self.input_layernorm = MIRARMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MIRARMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
            self,
            hidden_states: torch.Tensor,
            time_values: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            time_features: Optional[torch.Tensor] = None,
            key_time_values: Optional[torch.Tensor] = None,
            cache_layer_idx: Optional[int] = None,
            loop_step: Optional[int] = None,
            **kwargs,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, Optional[torch.FloatTensor], Optional[torch.FloatTensor]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead.`"
            )
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, sequence_length)` where padding elements are indicated by 0.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            time_values=time_values,
            key_time_values=key_time_values,
            cache_layer_idx=cache_layer_idx,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, router_logits = self.ffn_layer(
            hidden_states,
            time_features=time_features,
            loop_step=loop_step,
        )
        hidden_states = residual + hidden_states

        if not output_attentions:
            self_attn_weights = None

        if not use_cache:
            present_key_value = None
        return hidden_states, self_attn_weights, present_key_value, router_logits


# Middle-layer recurrent loop controller with zero-init gated residual injection.
class MIRALoopController(nn.Module):

    def __init__(self, config: MIRAConfig):
        super().__init__()
        num_recur = max(int(getattr(config, "num_loop_steps", 1)) - 1, 1)
        self.hidden_size = config.hidden_size
        self.loop_input_injection = bool(getattr(config, "loop_input_injection", True))
        self.loop_in_norm = MIRARMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.loop_in_gate = nn.Parameter(torch.full((num_recur, config.hidden_size), 0.5))
        self.loop_out_gate = nn.Parameter(torch.zeros(num_recur, config.hidden_size))
        self.loop_step_embed = nn.Parameter(torch.zeros(num_recur, config.hidden_size))

    def _mira_init_weights(self):
        if not self.loop_in_gate.is_meta:
            self.loop_in_gate.data.fill_(0.5)
        if not self.loop_out_gate.is_meta:
            self.loop_out_gate.data.zero_()
        if not self.loop_step_embed.is_meta:
            self.loop_step_embed.data.zero_()

    def prepare_input(self, h_init: torch.Tensor, h_prev: torch.Tensor, loop_idx: int) -> torch.Tensor:
        g_idx = min(max(int(loop_idx) - 1, 0), self.loop_in_gate.shape[0] - 1)
        normed_prev = self.loop_in_norm(h_prev)
        step_emb = self.loop_step_embed[g_idx].to(dtype=h_prev.dtype).view(1, 1, -1)
        if self.loop_input_injection:
            in_gate = torch.tanh(self.loop_in_gate[g_idx].to(dtype=h_prev.dtype)).view(1, 1, -1)
            return h_init + in_gate * normed_prev + step_emb
        return normed_prev + step_emb

    def combine_output(self, h_prev: torch.Tensor, core_out: torch.Tensor, loop_idx: int) -> torch.Tensor:
        g_idx = min(max(int(loop_idx) - 1, 0), self.loop_out_gate.shape[0] - 1)
        out_gate = torch.tanh(self.loop_out_gate[g_idx].to(dtype=core_out.dtype)).view(1, 1, -1)
        return h_prev + out_gate * core_out


class MIRAPreTrainedModel(PreTrainedModel):
    config_class = MIRAConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["MIRADecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = False
    _supports_cache_class = True

    @classmethod
    def _autoset_attn_implementation(
        cls,
        config,
        use_flash_attention_2: bool = False,
        torch_dtype: Optional[torch.dtype] = None,
        device_map=None,
        check_device_map: bool = True,
    ):
        needs_eager = getattr(config, "time_aware_rotary", True) or getattr(config, "use_time_decay_bias", False)
        requested = getattr(config, "_attn_implementation_internal", None)
        if needs_eager and (requested == "flash_attention_2" or use_flash_attention_2):
            logger.warning(
                "CT-RoPE and continuous time-decay attention bias require eager attention in this implementation. "
                "Falling back to 'eager'."
            )
            config._attn_implementation = "eager"
            use_flash_attention_2 = False
        return super()._autoset_attn_implementation(
            config,
            use_flash_attention_2=use_flash_attention_2,
            torch_dtype=torch_dtype,
            device_map=device_map,
            check_device_map=check_device_map,
        )

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, torch.nn.Linear):
            if getattr(module, "_mira_zero_init", False):
                _zero_linear(module, bias_fill=getattr(module, "_mira_bias_init", 0.0))
            elif getattr(module, "_skip_default_init", False):
                pass
            else:
                if nn.utils.parametrize.is_parametrized(module, "weight"):
                    w = module.parametrizations.weight.original
                    if not w.is_meta:
                        w.data.normal_(mean=0.0, std=std)
                elif not module.weight.is_meta:
                    module.weight.data.normal_(mean=0.0, std=std)
                if module.bias is not None and not module.bias.is_meta:
                    module.bias.data.zero_()
        elif isinstance(module, torch.nn.Embedding):
            if not module.weight.is_meta:
                module.weight.data.normal_(mean=0.0, std=std)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
        if hasattr(module, "_mira_init_weights") and callable(module._mira_init_weights):
            module._mira_init_weights()


class MIRAModel(MIRAPreTrainedModel):

    def __init__(self, config: MIRAConfig):
        super().__init__(config)
        self.embed_layer = MIRAInputEmbedding(config)
        self.use_input_time_features = getattr(config, "use_input_time_features", False)
        self.use_time_conditioned_router = getattr(config, "use_time_conditioned_router", False)
        self.use_additive_time_token = getattr(config, "use_additive_time_token", False)
        self.use_target_dt_conditioning = getattr(config, "use_target_dt_conditioning", False)
        if self.use_input_time_features or self.use_time_conditioned_router or self.use_additive_time_token:
            self.time_encoder = CausalTimeFeatureEncoder(config)
        else:
            self.time_encoder = None

        if self.use_target_dt_conditioning:
            self.target_dt_proj = _mark_zero_init(
                nn.Linear(1, config.hidden_size, bias=False), bias_fill=0.0
            )
        else:
            self.target_dt_proj = None

        self.use_calendar_features = bool(getattr(config, "use_calendar_features", False))
        if self.use_calendar_features:
            cal_dim = int(getattr(config, "calendar_feature_dim", 12))
            cal_hid = int(getattr(config, "calendar_hidden_dim", 128))
            self.calendar_input_in = nn.Linear(cal_dim, cal_hid, bias=True)
            if not self.calendar_input_in.weight.is_meta:
                nn.init.normal_(self.calendar_input_in.weight, mean=0.0, std=1.0 / math.sqrt(max(1, cal_dim)))
                nn.init.zeros_(self.calendar_input_in.bias)
            self.calendar_input_in._skip_default_init = True
            self.calendar_input_out = _mark_zero_init(
                nn.Linear(cal_hid, config.hidden_size, bias=False), bias_fill=0.0
            )
        else:
            self.calendar_input_in = None
            self.calendar_input_out = None

        self._attn_implementation = config._attn_implementation
        needs_eager = getattr(config, "time_aware_rotary", True) or getattr(config, "use_time_decay_bias", False)
        if needs_eager and self._attn_implementation == "flash_attention_2":
            logger.warning(
                "CT-RoPE and continuous time-decay attention bias require eager attention in this implementation. "
                "Falling back to 'eager'."
            )
            self._attn_implementation = "eager"
            config._attn_implementation = "eager"

        self.layers = nn.ModuleList(
            [MIRADecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )

        self.num_loop_steps = int(getattr(config, "num_loop_steps", 1))
        if hasattr(config, "get_loop_layer_range"):
            self.loop_start_layer, self.loop_end_layer = config.get_loop_layer_range()
        else:
            n_layers = config.num_hidden_layers
            self.loop_start_layer = n_layers // 3 if n_layers >= 3 else 0
            self.loop_end_layer = (n_layers - n_layers // 3) if n_layers >= 3 else n_layers
        if self.num_loop_steps > 1:
            self.loop_controller = MIRALoopController(config)
        else:
            self.loop_controller = None

        self.norm = MIRARMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False

        self.post_init()

    def get_input_embeddings(self):
        return self.embed_layer.emb_layer

    def set_input_embeddings(self, value):
        self.embed_layer.emb_layer = value

    def forward(
            self,
            input_ids: torch.FloatTensor = None,
            time_values: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            time_norm_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            normalize_time: bool = True,
            past_time_values: Optional[torch.FloatTensor] = None,
            prev_input_ids: Optional[torch.FloatTensor] = None,
            num_loop_steps: Optional[int] = None,
            target_dt: Optional[torch.Tensor] = None,
            calendar_features: Optional[torch.FloatTensor] = None,
    ) -> Union[Tuple, MoeModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            if len(input_ids.shape) == 2:
                input_ids = input_ids.unsqueeze(dim=-1)
            batch_size, seq_length, _ = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        past_key_values_length = 0
        cached_norm_past_t = None
        cached_last_input_ids = None
        if isinstance(past_key_values, Cache):
            cached_norm_past_t = getattr(past_key_values, "_mira_past_time_values", None)
            cached_last_input_ids = getattr(past_key_values, "_mira_last_input_ids", None)

        if use_cache:
            if not isinstance(past_key_values, Cache):
                if past_key_values is None:
                    past_key_values = DynamicCache()
                else:
                    legacy = past_key_values
                    past_key_values = DynamicCache()
                    for _l_idx, _kv in enumerate(legacy):
                        past_key_values.update(_kv[0], _kv[1], _l_idx)
            use_legacy_cache = False
            if hasattr(past_key_values, "get_usable_length"):
                past_key_values_length = past_key_values.get_usable_length(seq_length)
            else:
                past_key_values_length = past_key_values.get_seq_length()

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        raw_attention_mask = attention_mask

        if (
            past_key_values_length > 0
            and past_time_values is None
            and cached_norm_past_t is None
            and time_values is not None
            and time_values.shape[1] == past_key_values_length + seq_length
        ):
            past_time_values = time_values[:, :past_key_values_length]
            time_values = time_values[:, -seq_length:]

        resolved_past_time_values = None
        if (
            past_key_values_length > 0
            and cached_norm_past_t is not None
            and cached_norm_past_t.shape[1] == past_key_values_length
        ):
            resolved_past_time_values = cached_norm_past_t

        needs_time_norm = (
            getattr(self.config, "time_aware_rotary", False)
            or self.use_input_time_features
            or self.use_time_conditioned_router
            or getattr(self.config, "use_time_decay_bias", False)
        )

        if time_values is not None and needs_time_norm and normalize_time:
            alpha = getattr(self.config, "time_scale", 1.0)
            scale_method = getattr(self.config, "time_scale_method", "span")
            time_snap = getattr(self.config, "time_snap", "decimal")
            time_snap_step = getattr(self.config, "time_snap_step", 0.1)

            cur_time_mask = None
            past_time_mask = None
            if raw_attention_mask is not None and raw_attention_mask.dim() == 2:
                cur_time_mask = (
                    raw_attention_mask[:, -time_values.shape[1]:]
                    if raw_attention_mask.shape[1] >= time_values.shape[1]
                    else raw_attention_mask
                )
                if past_key_values_length > 0 and raw_attention_mask.shape[1] >= past_key_values_length + time_values.shape[1]:
                    past_time_mask = raw_attention_mask[:, :past_key_values_length]

            if time_norm_stats is not None:
                t_min, unit_step = time_norm_stats
                if resolved_past_time_values is None and past_time_values is not None and past_time_values.shape[1] > 0:
                    resolved_past_time_values = apply_time_normalization(
                        time_values=past_time_values,
                        t_min=t_min,
                        unit_step=unit_step,
                        alpha=alpha,
                        attention_mask=past_time_mask,
                        snap=time_snap,
                        snap_step=time_snap_step,
                        enforce_monotonic=(past_time_values.shape[1] > 1),
                    )
                prev_last_time = (
                    _extract_last_valid_time(resolved_past_time_values, past_time_mask)
                    if resolved_past_time_values is not None and resolved_past_time_values.shape[1] > 0
                    else None
                )
                time_values = apply_time_normalization(
                    time_values=time_values,
                    t_min=t_min,
                    unit_step=unit_step,
                    alpha=alpha,
                    attention_mask=cur_time_mask,
                    snap=time_snap,
                    snap_step=time_snap_step,
                    enforce_monotonic=(time_values.shape[1] > 1 or prev_last_time is not None),
                    prev_last_time=prev_last_time,
                )
            elif past_key_values_length > 0 and seq_length == 1:
                logger.warning_once(
                    "CT-RoPE received a single decode token with KV-cache (`seq_length=1`) without "
                    "`time_norm_stats`. Skipping per-step re-normalization to avoid collapsing time to 0.0; "
                    "pass `time_norm_stats` computed from the context window."
                )
                time_values = time_values.to(torch.float32) * float(alpha)
                if resolved_past_time_values is None and past_time_values is not None and past_time_values.shape[1] > 0:
                    resolved_past_time_values = past_time_values.to(torch.float32) * float(alpha)
            else:
                t_min, unit_step = compute_time_norm_stats(
                    time_values=time_values,
                    attention_mask=cur_time_mask,
                    scale_method=scale_method,
                )
                time_values = apply_time_normalization(
                    time_values=time_values,
                    t_min=t_min,
                    unit_step=unit_step,
                    alpha=alpha,
                    attention_mask=cur_time_mask,
                    snap=time_snap,
                    snap_step=time_snap_step,
                    enforce_monotonic=(time_values.shape[1] > 1),
                )
        elif resolved_past_time_values is None and past_time_values is not None and past_time_values.shape[1] > 0:
            resolved_past_time_values = past_time_values

        if time_values is not None:
            if resolved_past_time_values is not None and resolved_past_time_values.shape[1] > 0:
                key_time_values = torch.cat(
                    [resolved_past_time_values.to(device=time_values.device, dtype=time_values.dtype), time_values],
                    dim=1,
                )
            else:
                key_time_values = time_values
        else:
            key_time_values = None

        resolved_prev_input_ids = prev_input_ids if prev_input_ids is not None else cached_last_input_ids

        time_features = None
        if self.time_encoder is not None and time_values is not None:
            ref_dtype = (
                inputs_embeds.dtype
                if inputs_embeds is not None
                else self.embed_layer.emb_layer.weight.dtype
            )
            time_features = self.time_encoder(
                time_values=time_values,
                input_ids=input_ids,
                attention_mask=raw_attention_mask,
                past_time_values=resolved_past_time_values,
                prev_input_ids=resolved_prev_input_ids,
                dtype=ref_dtype,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_layer(input_ids, time_features=time_features)

        if self.target_dt_proj is not None and target_dt is not None:
            tdt = target_dt.to(dtype=inputs_embeds.dtype)
            if tdt.dim() == 1:
                tdt = tdt.view(-1, 1, 1)
            elif tdt.dim() == 2:
                if tdt.shape[1] == seq_length and seq_length > 1:
                    tdt = tdt.unsqueeze(-1)
                else:
                    tdt = tdt[:, :1].unsqueeze(-1)
            tdt = torch.log1p(tdt.clamp(min=0.0))
            scale = self.embed_layer._film_shift_scale().to(dtype=inputs_embeds.dtype)
            add = self.target_dt_proj(tdt) * scale
            if add.shape[1] == seq_length and seq_length > 1:
                inputs_embeds = inputs_embeds + add
            else:
                last_pos = seq_length - 1
                inputs_embeds = inputs_embeds.clone()
                inputs_embeds[:, last_pos:last_pos + 1, :] = (
                    inputs_embeds[:, last_pos:last_pos + 1, :] + add[:, :1, :]
                )

        # Optional zero-init calendar residual; strictly masked to exact zero when has_calendar == 0.
        if self.calendar_input_in is not None and self.calendar_input_out is not None and calendar_features is not None:
            cf = calendar_features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            c_act = cf[..., -1:].clamp(0.0, 1.0)
            cal_scale = self.embed_layer._film_shift_scale().to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            c_add = self.calendar_input_out(F.silu(self.calendar_input_in(cf))) * (cal_scale * c_act)
            inputs_embeds = inputs_embeds + c_add

        attention_mask = _prepare_4d_causal_attention_mask(
            attention_mask,
            (batch_size, seq_length),
            inputs_embeds,
            past_key_values_length,
            sliding_window=None,
        )

        hidden_states = inputs_embeds

        effective_loop_steps = self.num_loop_steps if num_loop_steps is None else int(num_loop_steps)
        if effective_loop_steps < 1:
            raise ValueError(f"num_loop_steps must be >= 1, got {effective_loop_steps}.")
        if effective_loop_steps > 1 and self.loop_controller is None:
            raise ValueError(
                f"Runtime num_loop_steps={effective_loop_steps} requested, but model was initialized with "
                "num_loop_steps=1 (no loop_controller). Initialize config.num_loop_steps > 1."
            )

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        all_router_logits = ()
        next_decoder_cache = None

        def _run_decoder_layer(decoder_layer, h_in, exec_idx, loop_step_val):
            if self.gradient_checkpointing and self.training:
                return self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    h_in,
                    time_values,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    time_features,
                    key_time_values,
                    exec_idx,
                    loop_step_val,
                )
            return decoder_layer(
                h_in,
                time_values=time_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                time_features=time_features,
                key_time_values=key_time_values,
                cache_layer_idx=exec_idx,
                loop_step=loop_step_val,
            )

        if effective_loop_steps == 1:
            for exec_idx, decoder_layer in enumerate(self.layers):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)
                loop_step_val = (
                    0
                    if (
                        self.loop_controller is not None
                        and self.loop_start_layer <= exec_idx < self.loop_end_layer
                    )
                    else None
                )
                layer_outputs = _run_decoder_layer(decoder_layer, hidden_states, exec_idx, loop_step_val)
                hidden_states = layer_outputs[0]
                all_router_logits += (layer_outputs[-1],)
                if output_attentions:
                    all_self_attns += (layer_outputs[1],)
                if use_cache:
                    next_decoder_cache = layer_outputs[2]
        else:
            loop_start = self.loop_start_layer
            loop_end = self.loop_end_layer
            exec_idx = 0

            for layer_idx in range(0, loop_start):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)
                layer_outputs = _run_decoder_layer(self.layers[layer_idx], hidden_states, exec_idx, None)
                exec_idx += 1
                hidden_states = layer_outputs[0]
                all_router_logits += (layer_outputs[-1],)
                if output_attentions:
                    all_self_attns += (layer_outputs[1],)
                if use_cache:
                    next_decoder_cache = layer_outputs[2]

            h_core_init = hidden_states
            for loop_idx in range(effective_loop_steps):
                if loop_idx == 0:
                    core_hidden = h_core_init
                else:
                    core_hidden = self.loop_controller.prepare_input(h_core_init, hidden_states, loop_idx)

                for layer_idx in range(loop_start, loop_end):
                    if output_hidden_states:
                        all_hidden_states += (core_hidden,)
                    layer_outputs = _run_decoder_layer(self.layers[layer_idx], core_hidden, exec_idx, loop_idx)
                    exec_idx += 1
                    core_hidden = layer_outputs[0]
                    all_router_logits += (layer_outputs[-1],)
                    if output_attentions:
                        all_self_attns += (layer_outputs[1],)
                    if use_cache:
                        next_decoder_cache = layer_outputs[2]

                if loop_idx == 0:
                    hidden_states = core_hidden
                else:
                    hidden_states = self.loop_controller.combine_output(hidden_states, core_hidden, loop_idx)

            for layer_idx in range(loop_end, len(self.layers)):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)
                layer_outputs = _run_decoder_layer(self.layers[layer_idx], hidden_states, exec_idx, None)
                exec_idx += 1
                hidden_states = layer_outputs[0]
                all_router_logits += (layer_outputs[-1],)
                if output_attentions:
                    all_self_attns += (layer_outputs[1],)
                if use_cache:
                    next_decoder_cache = layer_outputs[2]

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            if next_decoder_cache is not None and not use_legacy_cache:
                if key_time_values is not None:
                    next_decoder_cache._mira_past_time_values = key_time_values.detach()
                if input_ids is not None:
                    if raw_attention_mask is not None and raw_attention_mask.dim() == 2 and seq_length > 1:
                        cur_m = (
                            raw_attention_mask[:, -seq_length:]
                            if raw_attention_mask.shape[1] >= seq_length
                            else raw_attention_mask
                        )
                        pos_idx = torch.arange(seq_length, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
                        masked_pos = torch.where(cur_m.to(device=input_ids.device) > 0, pos_idx, torch.zeros_like(pos_idx))
                        last_idx = masked_pos.max(dim=1).values
                        b_idx = torch.arange(batch_size, device=input_ids.device)
                        next_decoder_cache._mira_last_input_ids = input_ids[b_idx, last_idx, :].unsqueeze(1).detach()
                    else:
                        next_decoder_cache._mira_last_input_ids = input_ids[:, -1:, :].detach()
            next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache

        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, next_cache, all_hidden_states, all_self_attns, all_router_logits]
                if v is not None
            )
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            router_logits=all_router_logits
        )
    

class ODEFunc(nn.Module):
    def __init__(self, config: MIRAConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.use_time = config.ode_func_use_time
        self.activation = ACT2FN[config.ode_func_activation]

        layers = []
        input_dim = self.hidden_size + 1 if self.use_time else self.hidden_size
        current_dim = input_dim

        for hidden_dim in config.ode_func_hidden_dims:
            layers.append(self._linear(current_dim, hidden_dim))
            layers.append(self.activation)
            current_dim = hidden_dim
        layers.append(self._linear(current_dim, self.hidden_size))
        self.net = nn.Sequential(*layers)

    def _linear(self, in_dim, out_dim):
        layer = nn.Linear(in_dim, out_dim)
        if getattr(self.config, "ode_func_spectral_norm", False):
            layer = nn.utils.parametrizations.spectral_norm(layer)
        return layer

    def forward(self, s, h, h_anchor: Optional[torch.Tensor] = None):
        if self.use_time:
            s_vec = torch.as_tensor(s, device=h.device, dtype=h.dtype).reshape(-1, 1)
            if s_vec.shape[0] == 1 and h.shape[0] > 1:
                s_vec = s_vec.expand(h.shape[0], 1)
            input_ode = torch.cat([s_vec, h], dim=-1)
            if self.net[0].in_features != self.hidden_size + 1:
                raise ValueError(
                    f"ODEFunc input layer dimension mismatch. Expected {self.hidden_size + 1}, "
                    f"got {self.net[0].in_features}. Set ode_func_use_time=False or adjust network."
                )
        else:
            input_ode = h

        x = input_ode
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                weight = layer.weight.to(dtype=x.dtype)
                bias = layer.bias.to(dtype=x.dtype) if layer.bias is not None else None
                x = F.linear(x, weight, bias)
            else:
                x = layer(x)
        return x


class GatedFiLMODEFunc(nn.Module):

    def __init__(self, config: MIRAConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.ode_hidden_dim = getattr(config, "ode_hidden_dim", None) or self.hidden_size
        self.use_time = getattr(config, "ode_func_use_time", True)
        self.num_freqs = int(getattr(config, "ode_num_freqs", 16))
        self.activation = ACT2FN[getattr(config, "ode_func_activation", "silu")]

        self.norm = MIRARMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.gate_proj = self._linear(self.hidden_size, self.ode_hidden_dim, bias=True)
        self.up_proj = self._linear(self.hidden_size, self.ode_hidden_dim, bias=True)
        if getattr(config, "ode_anchor_residual", True):
            self.anchor_proj = _mark_zero_init(
                self._linear(self.hidden_size, self.ode_hidden_dim, bias=False),
            )
        else:
            self.anchor_proj = None
        self.out_proj = _mark_zero_init(
            self._linear(self.ode_hidden_dim, self.hidden_size, bias=True),
            bias_fill=0.0,
        )

        if self.use_time:
            self.fourier_freqs = nn.Parameter(torch.empty(self.num_freqs))
            time_in_dim = 2 + 2 * self.num_freqs
            self.time_mlp_in = nn.Linear(time_in_dim, self.ode_hidden_dim)
            self.time_film_out = nn.Linear(self.ode_hidden_dim, 2 * self.ode_hidden_dim)
        else:
            self.fourier_freqs = None
            self.time_mlp_in = None
            self.time_film_out = None

        self.damping_raw = nn.Parameter(torch.full((self.hidden_size,), -2.0))
        self.damping_gate = nn.Parameter(torch.zeros(self.hidden_size))
        self._init_custom_params()

    def _linear(self, in_dim: int, out_dim: int, bias: bool = True) -> nn.Linear:
        layer = nn.Linear(in_dim, out_dim, bias=bias)
        if getattr(self.config, "ode_func_spectral_norm", False):
            layer = nn.utils.parametrizations.spectral_norm(layer)
        return layer

    def _init_custom_params(self):
        if self.fourier_freqs is not None and not self.fourier_freqs.is_meta:
            device = self.fourier_freqs.device
            dtype = self.fourier_freqs.dtype
            if self.num_freqs == 1:
                freqs = torch.tensor([1.0], device=device, dtype=torch.float32)
            else:
                freqs = torch.exp(
                    torch.linspace(math.log(0.1), math.log(10.0), self.num_freqs, device=device, dtype=torch.float32)
                )
            self.fourier_freqs.data.copy_(freqs.to(dtype=dtype))
        if not self.damping_raw.is_meta:
            self.damping_raw.data.fill_(-2.0)
        if not self.damping_gate.is_meta:
            self.damping_gate.data.zero_()

    def _mira_init_weights(self):
        self._init_custom_params()

    def forward(self, s, h: torch.Tensor, h_anchor: Optional[torch.Tensor] = None) -> torch.Tensor:
        variance = h.pow(2).mean(-1, keepdim=True)
        h_norm = h * torch.rsqrt(variance + self.norm.variance_epsilon)
        h_norm = h_norm * self.norm.weight.to(device=h.device, dtype=h.dtype)

        up_val = _fp_linear(self.up_proj, h_norm)
        if self.anchor_proj is not None:
            anchor = h if h_anchor is None else h_anchor
            a_var = anchor.pow(2).mean(-1, keepdim=True)
            a_norm = anchor * torch.rsqrt(a_var + self.norm.variance_epsilon)
            a_norm = a_norm * self.norm.weight.to(device=anchor.device, dtype=anchor.dtype)
            up_val = up_val + _fp_linear(self.anchor_proj, a_norm)
        h_mid = self.activation(_fp_linear(self.gate_proj, h_norm)) * up_val

        if self.use_time and self.fourier_freqs is not None:
            s_vec = torch.as_tensor(s, device=h.device, dtype=h.dtype).reshape(-1, 1)
            if s_vec.shape[0] == 1 and h.shape[0] > 1:
                s_vec = s_vec.expand(h.shape[0], 1)
            s_pos = s_vec.clamp(min=0.0)
            log_s = torch.log1p(s_pos)
            freqs = self.fourier_freqs.to(device=h.device, dtype=h.dtype).unsqueeze(0)
            angles = log_s * freqs
            t_raw = torch.cat(
                [s_pos.clamp(max=100.0), log_s, torch.sin(angles), torch.cos(angles)],
                dim=-1,
            )
            t_hid = self.activation(_fp_linear(self.time_mlp_in, t_raw))
            gamma, beta = _fp_linear(self.time_film_out, t_hid).chunk(2, dim=-1)
            h_mid = (1.0 + gamma) * h_mid + beta

        dh = _fp_linear(self.out_proj, h_mid)
        damping = (
            F.softplus(self.damping_raw.to(device=h.device, dtype=h.dtype))
            * torch.tanh(self.damping_gate.to(device=h.device, dtype=h.dtype))
        )
        return dh - damping.unsqueeze(0) * h


class HybridFiLMODEFunc(ODEFunc):

    def __init__(self, config: MIRAConfig):
        super().__init__(config)
        self.residual_ode = GatedFiLMODEFunc(config)

    def forward(self, s, h: torch.Tensor, h_anchor: Optional[torch.Tensor] = None) -> torch.Tensor:
        return super().forward(s, h, h_anchor=h_anchor) + self.residual_ode(s, h, h_anchor=h_anchor)


def _compress_ode_dt(dt: torch.Tensor, threshold: float = 4.0) -> torch.Tensor:
    """C^1-smooth logarithmic compression for extreme normalized gaps (dt > threshold)."""
    t = float(threshold)
    if t <= 0.0:
        return dt
    dt_excess = (dt - t).clamp(min=0.0)
    return torch.where(dt <= t, dt, t + t * torch.log1p(dt_excess / t))


# Low-rank skew-symmetric harmonic ODE residual for stable multi-period oscillation dynamics.
class SkewHarmonicODEResidual(nn.Module):

    DEFAULT_PERIODS = (6.0, 12.0, 24.0, 48.0, 72.0, 96.0, 144.0, 168.0)

    def __init__(self, config: MIRAConfig):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.rank = int(getattr(config, "ode_harmonic_rank", 32))
        self.num_periods = len(self.DEFAULT_PERIODS)
        self.norm = MIRARMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.u_proj = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.omega_in = nn.Linear(self.hidden_size, self.rank * 2, bias=True)
        self.omega_out = nn.Linear(self.rank * 2, self.rank, bias=True)
        self.rot_gate = nn.Parameter(torch.zeros(self.rank))

        self.log_periods = nn.Parameter(
            torch.tensor([math.log(v) for v in self.DEFAULT_PERIODS], dtype=torch.float32)
        )
        self.phase_mod = nn.Linear(self.hidden_size, 2 * self.num_periods, bias=True)
        self.phase_proj = nn.Linear(2 * self.num_periods, self.hidden_size, bias=False)
        self._init_custom_params()

    def _init_custom_params(self):
        if not self.rot_gate.is_meta:
            self.rot_gate.data.zero_()
        if not self.phase_proj.weight.is_meta:
            self.phase_proj.weight.data.zero_()
        if not self.log_periods.is_meta:
            vals = torch.tensor(
                [math.log(v) for v in self.DEFAULT_PERIODS],
                device=self.log_periods.device,
                dtype=self.log_periods.dtype,
            )
            self.log_periods.data.copy_(vals)

    def _mira_init_weights(self):
        self._init_custom_params()

    def prepare_cache(self, h_anchor: torch.Tensor):
        """Precompute anchor-only & weight-only terms ONCE per trajectory (eliminates ~80% RK4 overhead)."""
        eps = self.norm.variance_epsilon
        nw = self.norm.weight.to(device=h_anchor.device, dtype=h_anchor.dtype)
        a_n = h_anchor * torch.rsqrt(h_anchor.pow(2).mean(-1, keepdim=True) + eps) * nw
        U = F.normalize(self.u_proj.weight.to(device=h_anchor.device, dtype=h_anchor.dtype), dim=-1, eps=1e-6)
        V = F.normalize(self.v_proj.weight.to(device=h_anchor.device, dtype=h_anchor.dtype), dim=-1, eps=1e-6)
        w_hid = F.silu(_fp_linear(self.omega_in, a_n))
        omega = (
            0.5
            * torch.tanh(self.rot_gate.to(device=h_anchor.device, dtype=h_anchor.dtype)).unsqueeze(0)
            * torch.tanh(_fp_linear(self.omega_out, w_hid))
        )
        inv_periods = (2.0 * math.pi) / torch.exp(
            self.log_periods.to(device=h_anchor.device, dtype=h_anchor.dtype).clamp(math.log(2.0), math.log(512.0))
        )
        mod = _fp_linear(self.phase_mod, a_n)
        phase_w = self.phase_proj.weight.to(device=h_anchor.device, dtype=h_anchor.dtype)
        return (nw, U, V, omega, inv_periods.unsqueeze(0), mod, phase_w)

    def forward(
        self,
        s,
        h: torch.Tensor,
        h_anchor: Optional[torch.Tensor] = None,
        cache=None,
    ) -> torch.Tensor:
        eps = self.norm.variance_epsilon
        if cache is None:
            cache = self.prepare_cache(h if h_anchor is None else h_anchor)
        nw, U, V, omega, inv_p, mod, phase_w = cache
        h_n = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * nw

        vh = F.linear(h_n, V)
        uh = F.linear(h_n, U)
        dh_rot = F.linear(omega * vh, U.t()) - F.linear(omega * uh, V.t())

        s_vec = torch.as_tensor(s, device=h.device, dtype=h.dtype).reshape(-1, 1)
        if s_vec.shape[0] == 1 and h.shape[0] > 1:
            s_vec = s_vec.expand(h.shape[0], 1)
        angles = s_vec.clamp(min=0.0, max=2048.0) * inv_p
        basis = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        dh_phase = F.linear(basis * mod, phase_w)
        return dh_rot + dh_phase


# Causal context-query ODE controller with periodic phase resonance and optional calendar side-channel.
class ContinuousContextQueryController(nn.Module):

    DEFAULT_PERIODS = (6.0, 12.0, 24.0, 48.0, 72.0, 96.0, 144.0, 168.0)

    def __init__(self, config: MIRAConfig):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.dim = int(getattr(config, "ode_context_query_dim", 128))
        self.num_heads = int(getattr(config, "ode_context_query_heads", 4))
        self.head_dim = self.dim // self.num_heads
        self.num_periods = len(self.DEFAULT_PERIODS)

        self.norm_q = MIRARMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.norm_kv = MIRARMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.q_proj = nn.Linear(self.hidden_size, self.dim, bias=False)
        self.dt_proj = nn.Linear(2 * self.num_periods + 2, self.dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.dim, bias=False)

        self.log_periods = nn.Parameter(
            torch.tensor([math.log(v) for v in self.DEFAULT_PERIODS], dtype=torch.float32)
        )
        self.phase_weight = nn.Parameter(torch.full((self.num_heads, self.num_periods), 0.25))
        self.recency_decay = nn.Parameter(torch.full((self.num_heads,), 0.2))

        self.drive_out = nn.Linear(self.dim, self.hidden_size, bias=False)
        self.readout_out = nn.Linear(self.dim, self.hidden_size, bias=False)

        self.use_calendar_features = bool(getattr(config, "use_calendar_features", False))
        self.use_calendar_ctx_attn = bool(getattr(config, "use_calendar_ctx_attn", False)) and self.use_calendar_features
        if self.use_calendar_features:
            cal_dim = int(getattr(config, "calendar_feature_dim", 12))
            cal_hid = int(getattr(config, "calendar_hidden_dim", 128))
            self.cal_q_proj = nn.Linear(cal_dim, self.dim, bias=False)
            self.cal_drive_in = nn.Linear(cal_dim, cal_hid, bias=True)
            self.cal_drive_in._skip_default_init = True
            self.cal_drive_out = nn.Linear(cal_hid, self.hidden_size, bias=False)
            self.cal_read_in = nn.Linear(cal_dim, cal_hid, bias=True)
            self.cal_read_in._skip_default_init = True
            self.cal_read_out = nn.Linear(cal_hid, self.hidden_size, bias=False)
            if self.use_calendar_ctx_attn:
                self.cal_phase_weight = nn.Parameter(torch.zeros((self.num_heads, 5), dtype=torch.float32))
            else:
                self.cal_phase_weight = None
        else:
            self.cal_q_proj = None
            self.cal_drive_in = None
            self.cal_drive_out = None
            self.cal_read_in = None
            self.cal_read_out = None
            self.cal_phase_weight = None

        self._init_custom_params()

    def _init_custom_params(self):
        if not self.drive_out.weight.is_meta:
            self.drive_out.weight.data.zero_()
        if not self.readout_out.weight.is_meta:
            self.readout_out.weight.data.zero_()
        if self.cal_q_proj is not None and not self.cal_q_proj.weight.is_meta:
            self.cal_q_proj.weight.data.zero_()
        if self.cal_drive_in is not None and not self.cal_drive_in.weight.is_meta:
            nn.init.normal_(self.cal_drive_in.weight, mean=0.0, std=1.0 / math.sqrt(max(1, self.cal_drive_in.in_features)))
            nn.init.zeros_(self.cal_drive_in.bias)
        if self.cal_read_in is not None and not self.cal_read_in.weight.is_meta:
            nn.init.normal_(self.cal_read_in.weight, mean=0.0, std=1.0 / math.sqrt(max(1, self.cal_read_in.in_features)))
            nn.init.zeros_(self.cal_read_in.bias)
        if self.cal_drive_out is not None and not self.cal_drive_out.weight.is_meta:
            self.cal_drive_out.weight.data.zero_()
        if self.cal_read_out is not None and not self.cal_read_out.weight.is_meta:
            self.cal_read_out.weight.data.zero_()
        if self.cal_phase_weight is not None and not self.cal_phase_weight.is_meta:
            self.cal_phase_weight.data.zero_()
        if not self.log_periods.is_meta:
            vals = torch.tensor(
                [math.log(v) for v in self.DEFAULT_PERIODS],
                device=self.log_periods.device,
                dtype=self.log_periods.dtype,
            )
            self.log_periods.data.copy_(vals)
        if not self.phase_weight.is_meta:
            self.phase_weight.data.fill_(0.25)
        if not self.recency_decay.is_meta:
            self.recency_decay.data.fill_(0.2)

    def _mira_init_weights(self):
        self._init_custom_params()

    def forward(
        self,
        h_anchor: torch.Tensor,
        t_anchor: torch.Tensor,
        t_targets: torch.Tensor,
        ctx_hidden: torch.Tensor,
        ctx_times: torch.Tensor,
        ctx_mask: Optional[torch.Tensor] = None,
        q_cal: Optional[torch.Tensor] = None,
        ctx_cal: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, H = t_targets.shape
        M = ctx_hidden.shape[1]
        dtype = h_anchor.dtype
        device = h_anchor.device

        ctx_h = ctx_hidden.to(device=device, dtype=dtype)
        ctx_t = ctx_times.to(device=device, dtype=dtype)
        t_anc = t_anchor.to(device=device, dtype=dtype).reshape(N, 1)
        t_q = t_targets.to(device=device, dtype=dtype)

        eps_q = self.norm_q.variance_epsilon
        wq = self.norm_q.weight.to(device=device, dtype=dtype)
        a_n = h_anchor * torch.rsqrt(h_anchor.pow(2).mean(-1, keepdim=True) + eps_q) * wq

        eps_kv = self.norm_kv.variance_epsilon
        wkv = self.norm_kv.weight.to(device=device, dtype=dtype)
        c_n = ctx_h * torch.rsqrt(ctx_h.pow(2).mean(-1, keepdim=True) + eps_kv) * wkv

        periods = torch.exp(
            self.log_periods.to(device=device, dtype=dtype).clamp(math.log(2.0), math.log(512.0))
        )

        s_q = (t_q - t_anc).clamp(min=0.0, max=2048.0)
        ang_q = (2.0 * math.pi) * s_q.unsqueeze(-1) / periods.view(1, 1, -1)
        dt_feat = torch.cat(
            [
                (s_q / 64.0).clamp(max=32.0).unsqueeze(-1),
                torch.log1p(s_q).unsqueeze(-1),
                torch.sin(ang_q),
                torch.cos(ang_q),
            ],
            dim=-1,
        )

        q = (_fp_linear(self.q_proj, a_n).unsqueeze(1) + _fp_linear(self.dt_proj, dt_feat))
        qc = q_act = None
        if self.cal_q_proj is not None and q_cal is not None:
            qc = q_cal.to(device=device, dtype=dtype)
            q_act = qc[..., -1:].clamp(0.0, 1.0)
            q = q + _fp_linear(self.cal_q_proj, qc) * q_act
        k = _fp_linear(self.k_proj, c_n)
        v = _fp_linear(self.v_proj, c_n)

        q = q.view(N, H, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(N, M, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(N, M, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)

        dt_lag = (t_q.unsqueeze(-1) - ctx_t.unsqueeze(1)).clamp(min=0.0, max=4096.0)
        inv_p = (2.0 * math.pi) / periods
        pw = self.phase_weight.to(device=device, dtype=dtype).clamp(-3.0, 3.0)
        phase_bias = scores.new_zeros((N, self.num_heads, H, M))
        for pi in range(self.num_periods):
            c_val = torch.cos(dt_lag * inv_p[pi])
            phase_bias = phase_bias + c_val.unsqueeze(1) * pw[:, pi].view(1, self.num_heads, 1, 1)
        decay = F.softplus(self.recency_decay.to(device=device, dtype=dtype)).view(1, self.num_heads, 1, 1)
        scores = scores + phase_bias - decay * torch.log1p(dt_lag).unsqueeze(1)
        if self.cal_phase_weight is not None and qc is not None and ctx_cal is not None:
            cc = ctx_cal.to(device=device, dtype=dtype)
            cal_act = (qc[..., -1:] * cc[..., -1].unsqueeze(1)).clamp(0.0, 1.0)
            cw = self.cal_phase_weight.to(device=device, dtype=dtype).clamp(-3.0, 3.0)
            cal_bias = scores.new_zeros((N, self.num_heads, H, M))
            for pi in range(5):
                cos_sim = (
                    qc[..., pi].unsqueeze(-1) * cc[..., pi].unsqueeze(1)
                    + qc[..., 5 + pi].unsqueeze(-1) * cc[..., 5 + pi].unsqueeze(1)
                )
                cal_bias = cal_bias + (cos_sim * cal_act).unsqueeze(1) * cw[:, pi].view(1, self.num_heads, 1, 1)
            scores = scores + cal_bias

        if ctx_mask is not None:
            valid = ctx_mask.to(device=device, dtype=torch.bool)
            any_valid = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(any_valid, valid, torch.ones_like(valid))
            scores = scores.masked_fill(~safe_valid.view(N, 1, 1, M), -1e4)
            attn = torch.softmax(scores, dim=-1)
            attn = attn * any_valid.to(dtype=dtype).view(N, 1, 1, 1)
        else:
            attn = torch.softmax(scores, dim=-1)

        ctx_vec = torch.matmul(attn, v).transpose(1, 2).contiguous().view(N, H, self.dim)
        u_drive = _fp_linear(self.drive_out, ctx_vec)
        u_readout = _fp_linear(self.readout_out, ctx_vec)
        if self.cal_drive_out is not None and qc is not None and q_act is not None:
            cal_ode_scale = 0.15 * q_act
            u_drive = u_drive + _fp_linear(self.cal_drive_out, F.silu(_fp_linear(self.cal_drive_in, qc))) * cal_ode_scale
            u_readout = u_readout + _fp_linear(self.cal_read_out, F.silu(_fp_linear(self.cal_read_in, qc))) * cal_ode_scale
        return u_drive, u_readout


# Continuous-time Terminal ODE extrapolator (RK4/Heun) for arbitrary future query timestamps.
class TerminalODEBlock(nn.Module):
    def __init__(self, config: MIRAConfig):
        super().__init__()
        self.config = config
        self.ode_method = config.ode_solver_method
        self.ode_num_steps = int(getattr(config, "ode_num_steps", 4))
        self.ode_traj_substeps = int(getattr(config, "ode_traj_substeps", 1))
        self.ode_adaptive_substeps = bool(getattr(config, "ode_adaptive_substeps", True))
        self.ode_dt_compress_threshold = float(getattr(config, "ode_dt_compress_threshold", 4.0))
        self.atol = config.ode_solver_atol
        self.rtol = config.ode_solver_rtol
        self._use_builtin_solver = self.ode_method in BUILTIN_ODE_SOLVERS

        if not self._use_builtin_solver and not is_torchdiffeq_available:
            self.ode_func = None
            logger.error(
                f"TerminalODEBlock created with solver '{self.ode_method}', but torchdiffeq is not available."
            )
        else:
            ode_func_type = getattr(config, "ode_func_type", "mlp")
            if ode_func_type == "mlp":
                self.ode_func = ODEFunc(config)
            elif ode_func_type == "gated_film":
                self.ode_func = GatedFiLMODEFunc(config)
            elif ode_func_type == "hybrid_film":
                self.ode_func = HybridFiLMODEFunc(config)
            else:
                raise ValueError(
                    f"Unsupported ode_func_type: {ode_func_type}. Expected 'mlp', 'gated_film', or 'hybrid_film'."
                )

        harm_rank = int(getattr(config, "ode_harmonic_rank", 0))
        self.harmonic_ode = SkewHarmonicODEResidual(config) if harm_rank > 0 else None
        ctx_dim = int(getattr(config, "ode_context_query_dim", 0))
        self.context_controller = ContinuousContextQueryController(config) if ctx_dim > 0 else None
        self.context_query_len = int(getattr(config, "ode_context_query_len", 192))

    def _integrate_rk4(self, dynamics: nn.Module, h0: torch.Tensor, num_steps: Optional[int] = None) -> torch.Tensor:
        n_steps = int(num_steps or self.ode_num_steps)
        h = h0
        step = 1.0 / float(n_steps)
        for k in range(n_steps):
            tau = float(k) * step
            k1 = dynamics(tau, h)
            k2 = dynamics(tau + 0.5 * step, h + 0.5 * step * k1)
            k3 = dynamics(tau + 0.5 * step, h + 0.5 * step * k2)
            k4 = dynamics(tau + step, h + step * k3)
            h = h + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return h

    def _integrate_heun(self, dynamics: nn.Module, h0: torch.Tensor, num_steps: Optional[int] = None) -> torch.Tensor:
        n_steps = int(num_steps or self.ode_num_steps)
        h = h0
        step = 1.0 / float(n_steps)
        for k in range(n_steps):
            tau = float(k) * step
            k1 = dynamics(tau, h)
            k2 = dynamics(tau + step, h + step * k1)
            h = h + 0.5 * step * (k1 + k2)
        return h

    def forward(self, h_N: torch.Tensor, t_N: torch.Tensor, t_Nplus1: torch.Tensor):
        if self.ode_func is None:
            raise RuntimeError(
                f"ODE solver '{self.ode_method}' requires torchdiffeq, which is not installed. "
                "Use ode_solver_method='rk4' or 'heun' for built-in PyTorch solvers."
            )

        if h_N.dim() != 2:
            raise ValueError(f"Expected h_N [B, D], got {h_N.shape}")
        if h_N.shape[0] == 0:
            return h_N
        if t_N.dim() > 1 or t_Nplus1.dim() > 1:
            warnings.warn("ODE time inputs have >1 dim, ensure compatibility.")

        orig_dtype = h_N.dtype
        h_N_fp32 = h_N.to(torch.float32)

        delta_t = (
            t_Nplus1.to(device=h_N.device, dtype=torch.float32)
            - t_N.to(device=h_N.device, dtype=torch.float32)
        ).reshape(-1)
        if delta_t.shape[0] == 1 and h_N.shape[0] > 1:
            delta_t = delta_t.expand(h_N.shape[0])
        if delta_t.shape[0] != h_N.shape[0]:
            raise ValueError(f"delta_t has {delta_t.shape[0]} entries but batch size is {h_N.shape[0]}")
        delta_t = _compress_ode_dt(delta_t.clamp(min=0.0), threshold=self.ode_dt_compress_threshold)

        n_steps = self.ode_num_steps
        if self.ode_adaptive_substeps and self.ode_method in BUILTIN_ODE_SOLVERS:
            max_dt = float(delta_t.detach().max().item())
            if math.isfinite(max_dt) and max_dt > 1.0:
                n_steps = min(16, max(self.ode_num_steps, int(math.ceil(max_dt * self.ode_num_steps))))

        dynamics = _RescaledODEDynamics(self.ode_func, delta_t, h_anchor=h_N_fp32, harmonic_ode=self.harmonic_ode)

        autocast_ctx = (
            torch.amp.autocast(device_type=h_N.device.type, enabled=False)
            if h_N.device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            if self.ode_method == "rk4":
                out_fp32 = self._integrate_rk4(dynamics, h_N_fp32, num_steps=n_steps)
            elif self.ode_method == "heun":
                out_fp32 = self._integrate_heun(dynamics, h_N_fp32, num_steps=n_steps)
            else:
                t_eval = torch.tensor([0.0, 1.0], device=h_N.device, dtype=torch.float32)
                solution = odeint(
                    dynamics,
                    h_N_fp32,
                    t_eval,
                    method=self.ode_method,
                    atol=self.atol,
                    rtol=self.rtol,
                    adjoint_params=tuple(p for p in self.ode_func.parameters() if p.requires_grad),
                )
                out_fp32 = solution[-1]
        return out_fp32.to(dtype=orig_dtype)

    def forward_trajectory(
        self,
        h_N: torch.Tensor,
        t_N: torch.Tensor,
        t_targets: torch.Tensor,
        substeps: Optional[int] = None,
        ctx_hidden: Optional[torch.Tensor] = None,
        ctx_times: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
        q_cal: Optional[torch.Tensor] = None,
        ctx_cal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Integrate a continuous latent ODE trajectory from (h_N, t_N) along future timestamps [N, H]."""
        if self.ode_func is None:
            raise RuntimeError(
                f"ODE solver '{self.ode_method}' requires torchdiffeq, which is not installed."
            )
        if h_N.dim() != 2:
            raise ValueError(f"Expected h_N [N, D], got {h_N.shape}")
        if t_targets.dim() == 1:
            t_targets = t_targets.unsqueeze(1)
        N, H = t_targets.shape
        if N == 0 or H == 0:
            return h_N.new_empty((N, H, h_N.shape[-1]))

        orig_dtype = h_N.dtype
        h_anchor = h_N.to(torch.float32)
        h_cur = h_anchor
        t_anchor = t_N.to(device=h_N.device, dtype=torch.float32).reshape(-1)
        if t_anchor.shape[0] == 1 and N > 1:
            t_anchor = t_anchor.expand(N)
        t_cur = t_anchor
        t_targets_f = t_targets.to(device=h_N.device, dtype=torch.float32)
        base_sub = int(substeps or self.ode_traj_substeps)

        autocast_ctx = (
            torch.amp.autocast(device_type=h_N.device.type, enabled=False)
            if h_N.device.type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        states = []
        with autocast_ctx:
            harm_cache = self.harmonic_ode.prepare_cache(h_anchor) if self.harmonic_ode is not None else None
            u_drive_all = u_readout_all = None
            if (
                self.context_controller is not None
                and ctx_hidden is not None
                and ctx_times is not None
                and ctx_hidden.shape[1] > 0
            ):
                u_drive_all, u_readout_all = self.context_controller(
                    h_anchor=h_anchor,
                    t_anchor=t_anchor,
                    t_targets=t_targets_f,
                    ctx_hidden=ctx_hidden,
                    ctx_times=ctx_times,
                    ctx_mask=ctx_mask,
                    q_cal=q_cal,
                    ctx_cal=ctx_cal,
                )
            for step_idx in range(H):
                t_next = t_targets_f[:, step_idx]
                dt = _compress_ode_dt((t_next - t_cur).clamp(min=0.0), threshold=self.ode_dt_compress_threshold)
                s_offset = (t_cur - t_anchor).clamp(min=0.0)
                n_sub = base_sub
                if self.ode_adaptive_substeps:
                    max_dt = float(dt.detach().max().item())
                    if math.isfinite(max_dt) and max_dt > 1.0:
                        n_sub = min(8, max(base_sub, int(math.ceil(max_dt * base_sub))))
                u_step = u_drive_all[:, step_idx, :] if u_drive_all is not None else None
                dynamics = _RescaledODEDynamics(
                    self.ode_func,
                    dt,
                    h_anchor=h_anchor,
                    s_offset=s_offset,
                    harmonic_ode=self.harmonic_ode,
                    harmonic_cache=harm_cache,
                    u_drive=u_step,
                )
                if self.ode_method == "heun":
                    h_cur = self._integrate_heun(dynamics, h_cur, num_steps=n_sub)
                elif self.ode_method == "rk4" or not is_torchdiffeq_available:
                    h_cur = self._integrate_rk4(dynamics, h_cur, num_steps=n_sub)
                else:
                    t_eval = torch.tensor([0.0, 1.0], device=h_N.device, dtype=torch.float32)
                    sol = odeint(
                        dynamics, h_cur, t_eval, method=self.ode_method, atol=self.atol, rtol=self.rtol,
                        adjoint_params=tuple(p for p in self.ode_func.parameters() if p.requires_grad),
                    )
                    h_cur = sol[-1]
                t_cur = torch.maximum(t_cur, t_next)
                states.append(h_cur)
            traj_out = torch.stack(states, dim=1)
            if u_readout_all is not None:
                traj_out = traj_out + u_readout_all
        return traj_out.to(dtype=orig_dtype)


class _RescaledODEDynamics(nn.Module):

    def __init__(
        self,
        ode_func: nn.Module,
        delta_t: torch.Tensor,
        h_anchor: Optional[torch.Tensor] = None,
        s_offset: Optional[torch.Tensor] = None,
        harmonic_ode: Optional[nn.Module] = None,
        harmonic_cache=None,
        u_drive: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ode_func = ode_func
        self.delta_t = delta_t
        self.h_anchor = h_anchor
        self.s_offset = s_offset
        self.harmonic_ode = harmonic_ode
        self.harmonic_cache = harmonic_cache
        self.u_drive = u_drive

    def forward(self, tau, h):
        s = tau * self.delta_t if self.s_offset is None else (self.s_offset + tau * self.delta_t)
        f = self.ode_func(s, h, h_anchor=self.h_anchor)
        if self.harmonic_ode is not None:
            f = f + self.harmonic_ode(s, h, h_anchor=self.h_anchor, cache=self.harmonic_cache)
        if self.u_drive is not None:
            f = f + self.u_drive
        return self.delta_t.unsqueeze(-1) * f


class MIRAOutputLayer(nn.Module):

    def __init__(self, hidden_size: int, horizon_length: int, input_size: int = 1):
        super().__init__()

        self.out_layer = nn.Linear(
            hidden_size,
            input_size * horizon_length,
            bias=False,
        )

    def forward(self, x):
        return self.out_layer(x)


class MIRAQuantileSpreadHead(nn.Module):

    def __init__(self, hidden_size: int, horizon_length: int, input_size: int, quantiles: List[float]):
        super().__init__()
        self.out_dim = input_size * horizon_length
        self.quantiles = list(quantiles)
        median_indices = [i for i, q in enumerate(self.quantiles) if abs(q - 0.5) < 1e-6]
        if not median_indices:
            raise ValueError(f"quantiles must contain 0.5, got {self.quantiles}")
        self.median_idx = median_indices[0]
        self.num_lower = self.median_idx
        self.num_upper = len(self.quantiles) - 1 - self.median_idx
        self.num_spreads = self.num_lower + self.num_upper

        self.spread_layer = _mark_zero_init(
            nn.Linear(hidden_size, self.out_dim * self.num_spreads, bias=True),
            bias_fill=-1.5,
        )

    def forward(self, hidden_states: torch.Tensor, median_pred: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        raw = self.spread_layer(hidden_states).view(bsz, seq_len, self.out_dim, self.num_spreads)
        deltas = F.softplus(raw.to(torch.float32)).to(median_pred.dtype) + 1e-6

        parts = []
        if self.num_lower > 0:
            lower_deltas = deltas[..., : self.num_lower]
            lower_offsets = torch.flip(
                torch.cumsum(torch.flip(lower_deltas, dims=[-1]), dim=-1),
                dims=[-1],
            )
            parts.append(median_pred.unsqueeze(-1) - lower_offsets)
        parts.append(median_pred.unsqueeze(-1))
        if self.num_upper > 0:
            upper_deltas = deltas[..., self.num_lower :]
            upper_offsets = torch.cumsum(upper_deltas, dim=-1)
            parts.append(median_pred.unsqueeze(-1) + upper_offsets)
        return torch.cat(parts, dim=-1)


class MIRAScaleHead(nn.Module):

    def __init__(self, hidden_size: int, horizon_length: int, input_size: int = 1, min_sigma: float = 1e-3):
        super().__init__()
        self.min_sigma = float(min_sigma)
        target = max(1.0 - self.min_sigma, 1e-4)
        bias_fill = math.log(math.expm1(target))
        self.scale_layer = _mark_zero_init(
            nn.Linear(hidden_size, input_size * horizon_length, bias=True),
            bias_fill=bias_fill,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raw = self.scale_layer(hidden_states)
        sigma = F.softplus(raw.to(torch.float32)) + self.min_sigma
        return sigma.to(dtype=hidden_states.dtype)


class MIRADirectHorizonHead(nn.Module):

    def __init__(self, hidden_size: int, horizon_length: int, input_size: int = 1, mlp_hidden_dim: int = 0):
        super().__init__()
        out_dim = input_size * horizon_length
        self.out_layer = nn.Linear(hidden_size, out_dim, bias=True)
        if mlp_hidden_dim > 0:
            self.mlp_in = nn.Linear(hidden_size, mlp_hidden_dim, bias=True)
            self.mlp_out = nn.Linear(mlp_hidden_dim, out_dim, bias=False)
            self.mlp_out._mira_zero_init = True
        else:
            self.mlp_in = None
            self.mlp_out = None

    def forward(self, x):
        y = self.out_layer(x)
        if self.mlp_in is not None:
            y = y + self.mlp_out(F.silu(self.mlp_in(x)))
        return y


class MIRAForPrediction(MIRAPreTrainedModel, MIRAGenerationMixin):

    def __init__(self, config: MIRAConfig):
        config.horizon_lengths = [1]
        super().__init__(config)
        self.config = config
        self.apply_aux_loss = config.apply_aux_loss
        self.num_experts_per_tok = config.num_experts_per_tok
        self.router_aux_loss_factor = config.router_aux_loss_factor

        '''
        hard code for 1 lm_head
        '''
        self.model = MIRAModel(config)

        self.use_terminal_ode = getattr(config, "use_terminal_ode", True)
        if self.use_terminal_ode:
            ode_method = getattr(config, "ode_solver_method", "dopri5")
            if ode_method not in BUILTIN_ODE_SOLVERS and not is_torchdiffeq_available:
                logger.error(
                    f"use_terminal_ode=True with solver '{ode_method}' but torchdiffeq is not installed. "
                    "ODE block disabled (use ode_solver_method='rk4' or 'heun' for built-in solvers)."
                )
                self.ode_extrapolation_block = None
                self.use_terminal_ode = False
            else:
                self.ode_extrapolation_block = TerminalODEBlock(config)
        else:
            self.ode_extrapolation_block = None

        lm_head_list = []
        self.horizon_length_map = {}
        for i, horizon_length in enumerate(config.horizon_lengths):
            lm_head_list.append(
                MIRAOutputLayer(
                    hidden_size=self.config.hidden_size,
                    input_size=self.config.input_size,
                    horizon_length=horizon_length,
                )
            )
            self.horizon_length_map[horizon_length] = i
        self.lm_heads = nn.ModuleList(lm_head_list)

        self.direct_horizon_length = int(getattr(config, "direct_horizon_length", 0))
        if self.direct_horizon_length > 0:
            self.direct_head = MIRADirectHorizonHead(
                hidden_size=self.config.hidden_size,
                horizon_length=self.direct_horizon_length,
                input_size=self.config.input_size,
                mlp_hidden_dim=int(getattr(config, "direct_head_hidden_dim", 0)),
            )
        else:
            self.direct_head = None

        self.loss_type = getattr(config, "loss_type", "huber")
        if self.loss_type == "quantile":
            self.quantile_spread_heads = nn.ModuleList(
                [
                    MIRAQuantileSpreadHead(
                        hidden_size=self.config.hidden_size,
                        horizon_length=horizon_length,
                        input_size=self.config.input_size,
                        quantiles=self.config.quantiles,
                    )
                    for horizon_length in config.horizon_lengths
                ]
            )
            self.scale_heads = None
        elif self.loss_type == "gaussian_nll":
            self.quantile_spread_heads = None
            self.scale_heads = nn.ModuleList(
                [
                    MIRAScaleHead(
                        hidden_size=self.config.hidden_size,
                        horizon_length=horizon_length,
                        input_size=self.config.input_size,
                        min_sigma=self.config.nll_min_sigma,
                    )
                    for horizon_length in config.horizon_lengths
                ]
            )
        else:
            self.quantile_spread_heads = None
            self.scale_heads = None

        self.loss_function = torch.nn.HuberLoss(reduction='none', delta=2.0)

        self.post_init()


    @staticmethod
    def _extract_causal_context(
        hidden_states_all: torch.Tensor,
        ode_t_all: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        batch_idx: torch.Tensor,
        anchor_idx: torch.Tensor,
        max_len: int,
        cal_all: Optional[torch.Tensor] = None,
    ):
        """Vectorized strictly-causal gather of trailing <= max_len context states ending at anchor_idx."""
        dev = hidden_states_all.device
        q_len = int(hidden_states_all.shape[1])
        eff_m = min(int(max_len), q_len)
        offs = torch.arange(eff_m, device=dev, dtype=torch.long) - (eff_m - 1)
        pos = anchor_idx.to(device=dev, dtype=torch.long).unsqueeze(1) + offs.unsqueeze(0)
        valid = pos >= 0
        pos_c = pos.clamp(min=0, max=q_len - 1)
        b_exp = batch_idx.to(device=dev, dtype=torch.long).unsqueeze(1).expand_as(pos_c)
        ctx_h = hidden_states_all[b_exp, pos_c]
        ctx_t = ode_t_all.to(device=dev)[b_exp, pos_c]
        if attn_mask is not None:
            am = attn_mask.to(device=dev)
            if am.dim() == 2 and am.shape[1] == q_len:
                valid = valid & (am[b_exp, pos_c] > 0)
        if cal_all is not None:
            ctx_c = cal_all.to(device=dev)[b_exp, pos_c]
            return ctx_h, ctx_t, valid, ctx_c
        return ctx_h, ctx_t, valid

    def _compute_traj_slope_loss(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        loss_masks: Optional[torch.Tensor],
        times: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Continuous-time normalized first-derivative (slope) matching loss on trajectory [N, H]."""
        if predictions.shape[1] < 2:
            return None
        pred_f = predictions.float()
        lbl_f = labels.to(device=pred_f.device, dtype=torch.float32)
        if pred_f.dim() == 3 and lbl_f.dim() == 2:
            lbl_f = lbl_f.unsqueeze(-1)
        if pred_f.dim() == 2:
            pred_f = pred_f.unsqueeze(-1)
            lbl_f = lbl_f.unsqueeze(-1)
        if pred_f.shape[-1] > lbl_f.shape[-1]:
            pred_f = pred_f[..., : lbl_f.shape[-1]]
        t_f = times.to(device=pred_f.device, dtype=torch.float32)
        dt = (t_f[:, 1:] - t_f[:, :-1]).clamp(min=0.0)
        denom = torch.sqrt(dt * dt + 0.25).unsqueeze(-1)
        v_pred = (pred_f[:, 1:] - pred_f[:, :-1]) / denom
        v_true = (lbl_f[:, 1:] - lbl_f[:, :-1]) / denom
        raw = self.loss_function(v_pred, v_true)
        if loss_masks is not None:
            m = loss_masks.to(device=pred_f.device, dtype=torch.float32)
            if m.dim() == 2:
                m = m.unsqueeze(-1)
            m_pair = (m[:, 1:] > 0).to(torch.float32) * (m[:, :-1] > 0).to(torch.float32)
            denom_m = m_pair.sum()
            if float(denom_m.detach().item()) < 1e-6:
                return None
            return (raw * m_pair).sum() / denom_m.clamp(min=1.0)
        return raw.mean()

    def _compute_traj_fft_loss(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        loss_masks: Optional[torch.Tensor],
        times: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Complex rFFT spectral amplitude+phase loss on uniformly sampled valid trajectory rows."""
        H = int(predictions.shape[1])
        if H < 8:
            return None
        pred_f = predictions.float()
        lbl_f = labels.to(device=pred_f.device, dtype=torch.float32)
        if pred_f.dim() == 3 and lbl_f.dim() == 2:
            lbl_f = lbl_f.unsqueeze(-1)
        if pred_f.dim() == 2:
            pred_f = pred_f.unsqueeze(-1)
            lbl_f = lbl_f.unsqueeze(-1)
        if pred_f.shape[-1] > lbl_f.shape[-1]:
            pred_f = pred_f[..., : lbl_f.shape[-1]]
        t_f = times.to(device=pred_f.device, dtype=torch.float32)
        dt = (t_f[:, 1:] - t_f[:, :-1]).clamp(min=0.0)
        dt_mean = dt.mean(dim=1).clamp(min=1e-4)
        is_uniform = (dt.std(dim=1) / dt_mean) < 0.05
        if loss_masks is not None:
            m = loss_masks.to(device=pred_f.device, dtype=torch.float32)
            if m.dim() == 3:
                m = m.min(dim=-1).values
            is_uniform = is_uniform & (m > 0.5).all(dim=1)
        sel = torch.where(is_uniform)[0]
        if sel.numel() == 0:
            return None
        scale = 1.0 / math.sqrt(float(H))
        fp = torch.fft.rfft(pred_f[sel], dim=1) * scale
        ft = torch.fft.rfft(lbl_f[sel], dim=1) * scale
        return 0.5 * (self.loss_function(fp.real, ft.real).mean() + self.loss_function(fp.imag, ft.imag).mean())

    @staticmethod
    def is_calendar_module_param(name: str) -> bool:
        """Return True ONLY for the newly added optional calendar side-channel parameters."""
        cal_markers = (
            "calendar_input_",
            "cal_q_proj",
            "cal_drive_",
            "cal_read_",
            "cal_phase_weight",
        )
        return any(marker in name for marker in cal_markers)

    @staticmethod
    def is_new_module_param(name: str) -> bool:
        """Return True if `name` belongs to newly introduced time/ODE/probabilistic/loop modules."""
        new_markers = (
            "time_encoder",
            "time_film_proj",
            "time_add_proj",
            "target_dt_proj",
            "time_router_proj",
            "log_freq_scale",
            "time_decay_",
            "ode_extrapolation_block",
            "quantile_spread_heads",
            "scale_heads",
            "loop_controller",
            "calendar_input_",
            "cal_q_proj",
            "cal_drive_",
            "cal_read_",
            "cal_phase_weight",
            "loop_in_norm",
            "loop_in_gate",
            "loop_out_gate",
            "loop_step_embed",
            "loop_router_bias",
            "direct_head",
        )
        return any(marker in name for marker in new_markers)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_heads[0].out_layer

    def set_output_embeddings(self, new_layer):
        self.lm_heads[0].out_layer = new_layer

    def _tie_weights(self):
        pass

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward(
            self,
            input_ids: torch.FloatTensor = None,
            time_values: Optional[torch.FloatTensor] = None,
            next_target_time_values: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.FloatTensor] = None,
            loss_masks: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            max_horizon_length: Optional[int] = None,
            time_norm_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            normalize_time: bool = True,
            past_time_values: Optional[torch.FloatTensor] = None,
            prev_input_ids: Optional[torch.FloatTensor] = None,
            jump_anchor_indices: Optional[torch.LongTensor] = None,
            jump_target_time_values: Optional[torch.FloatTensor] = None,
            jump_labels: Optional[torch.FloatTensor] = None,
            jump_loss_masks: Optional[torch.FloatTensor] = None,
            future_time_values: Optional[torch.FloatTensor] = None,
            traj_anchor_indices: Optional[torch.LongTensor] = None,
            traj_target_time_values: Optional[torch.FloatTensor] = None,
            traj_labels: Optional[torch.FloatTensor] = None,
            traj_loss_masks: Optional[torch.FloatTensor] = None,
            num_loop_steps: Optional[int] = None,
            past_ode_ctx_hidden: Optional[torch.FloatTensor] = None,
            past_ode_ctx_times: Optional[torch.FloatTensor] = None,
            past_ode_ctx_cal: Optional[torch.FloatTensor] = None,
            calendar_features: Optional[torch.FloatTensor] = None,
            traj_calendar_features: Optional[torch.FloatTensor] = None,
            future_calendar_features: Optional[torch.FloatTensor] = None,
    ) -> Union[Tuple, MIRACausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        ode_ctx_hidden_out = None
        ode_ctx_times_out = None
        ode_ctx_cal_out = None

        if input_ids is not None:
            batch_size, q_len = input_ids.shape[0], input_ids.shape[1]
        elif inputs_embeds is not None:
            batch_size, q_len = inputs_embeds.shape[0], inputs_embeds.shape[1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        past_len = 0
        cached_norm_past_t = None
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                past_len = past_key_values.get_seq_length()
                cached_norm_past_t = getattr(past_key_values, "_mira_past_time_values", None)
            elif len(past_key_values) > 0 and past_key_values[0] is not None:
                past_len = past_key_values[0][0].shape[2]
        has_past = past_len > 0

        if (
            has_past
            and past_time_values is None
            and cached_norm_past_t is None
            and time_values is not None
            and time_values.shape[1] == past_len + q_len
        ):
            past_time_values = time_values[:, :past_len]
            time_values = time_values[:, -q_len:]

        cur_attn_mask = None
        past_attn_mask = None
        last_valid_idx = None
        if attention_mask is not None and attention_mask.dim() == 2:
            cur_attn_mask = (
                attention_mask[:, -q_len:]
                if attention_mask.shape[1] >= q_len
                else attention_mask
            )
            if has_past and attention_mask.shape[1] >= past_len + q_len:
                past_attn_mask = attention_mask[:, :past_len]
            if q_len > 1:
                pos_idx = torch.arange(q_len, device=cur_attn_mask.device).unsqueeze(0).expand(batch_size, -1)
                masked_pos = torch.where(cur_attn_mask > 0, pos_idx, torch.zeros_like(pos_idx))
                last_valid_idx = masked_pos.max(dim=1).values

        raw_time_last = None
        if time_values is not None:
            if last_valid_idx is not None and time_values.shape[1] == q_len:
                batch_indices = torch.arange(batch_size, device=time_values.device)
                raw_time_last = time_values[batch_indices, last_valid_idx]
            else:
                raw_time_last = time_values[:, -1]

        alpha = getattr(self.config, "time_scale", 1.0)
        scale_method = getattr(self.config, "time_scale_method", "span")
        time_snap = getattr(self.config, "time_snap", "decimal")
        time_snap_step = getattr(self.config, "time_snap_step", 0.1)

        model_time_values = time_values
        model_past_time_values = past_time_values
        ode_t_all = time_values
        ode_t_last = raw_time_last
        ode_t_next = next_target_time_values
        ode_t_jump = jump_target_time_values
        ode_t_future = future_time_values
        ode_t_traj = traj_target_time_values
        model_normalize_time = False

        if time_values is not None and normalize_time:
            if time_norm_stats is not None:
                active_stats = time_norm_stats
            elif has_past and q_len == 1:
                active_stats = None
            else:
                active_stats = compute_time_norm_stats(
                    time_values=time_values,
                    attention_mask=cur_attn_mask,
                    scale_method=scale_method,
                )

            if active_stats is not None:
                t_min, unit_step = active_stats
                if cached_norm_past_t is not None and cached_norm_past_t.shape[1] == past_len:
                    model_past_time_values = cached_norm_past_t
                elif past_time_values is not None and past_time_values.shape[1] > 0:
                    model_past_time_values = apply_time_normalization(
                        time_values=past_time_values,
                        t_min=t_min,
                        unit_step=unit_step,
                        alpha=alpha,
                        attention_mask=past_attn_mask,
                        snap=time_snap,
                        snap_step=time_snap_step,
                        enforce_monotonic=(past_time_values.shape[1] > 1),
                    )
                else:
                    model_past_time_values = None

                prev_last_time = (
                    _extract_last_valid_time(model_past_time_values, past_attn_mask)
                    if model_past_time_values is not None and model_past_time_values.shape[1] > 0
                    else None
                )
                model_time_values = apply_time_normalization(
                    time_values=time_values,
                    t_min=t_min,
                    unit_step=unit_step,
                    alpha=alpha,
                    attention_mask=cur_attn_mask,
                    snap=time_snap,
                    snap_step=time_snap_step,
                    enforce_monotonic=(time_values.shape[1] > 1 or prev_last_time is not None),
                    prev_last_time=prev_last_time,
                )
                ode_t_all = apply_time_normalization(
                    time_values=time_values,
                    t_min=t_min,
                    unit_step=unit_step,
                    alpha=alpha,
                    attention_mask=cur_attn_mask,
                    snap=None,
                    enforce_monotonic=False,
                )
                if last_valid_idx is not None and ode_t_all.shape[1] == q_len:
                    batch_indices = torch.arange(batch_size, device=ode_t_all.device)
                    ode_t_last = ode_t_all[batch_indices, last_valid_idx.to(ode_t_all.device)]
                else:
                    ode_t_last = ode_t_all[:, -1]

                if next_target_time_values is not None:
                    ode_t_next = apply_time_normalization(
                        time_values=next_target_time_values,
                        t_min=t_min,
                        unit_step=unit_step,
                        alpha=alpha,
                        snap=None,
                        enforce_monotonic=False,
                    )
                if jump_target_time_values is not None:
                    ode_t_jump = apply_time_normalization(
                        time_values=jump_target_time_values,
                        t_min=t_min,
                        unit_step=unit_step,
                        alpha=alpha,
                        snap=None,
                        enforce_monotonic=False,
                    )
                if future_time_values is not None:
                    ode_t_future = apply_time_normalization(
                        time_values=future_time_values,
                        t_min=t_min,
                        unit_step=unit_step,
                        alpha=alpha,
                        snap=None,
                        enforce_monotonic=False,
                    )
                if traj_target_time_values is not None:
                    _tb, _tm, _th = traj_target_time_values.shape
                    ode_t_traj = apply_time_normalization(
                        time_values=traj_target_time_values.reshape(_tb, _tm * _th),
                        t_min=t_min,
                        unit_step=unit_step,
                        alpha=alpha,
                        snap=None,
                        enforce_monotonic=False,
                    ).reshape(_tb, _tm, _th)
                model_normalize_time = False
            else:
                model_normalize_time = True

        target_dt = None
        if self.model.target_dt_proj is not None and ode_t_last is not None:
            if ode_t_next is not None and ode_t_next.dim() == 2 and ode_t_next.shape[1] == q_len and q_len > 1 and ode_t_all is not None:
                target_dt = (ode_t_next - ode_t_all).clamp(min=0.0).unsqueeze(-1)
            else:
                _t_nxt = ode_t_next if ode_t_next is not None else ode_t_future
                if _t_nxt is not None:
                    _tn = _t_nxt if _t_nxt.dim() == 2 else _t_nxt.unsqueeze(1)
                    _tl = ode_t_last if ode_t_last.dim() == 2 else ode_t_last.unsqueeze(1)
                    _dt_last = (_tn[:, :1] - _tl).clamp(min=0.0)
                    if q_len > 1 and ode_t_all is not None:
                        _dt_seq = torch.zeros((batch_size, q_len), device=ode_t_all.device, dtype=ode_t_all.dtype)
                        _dt_seq[:, :-1] = (ode_t_all[:, 1:] - ode_t_all[:, :-1]).clamp(min=0.0)
                        if last_valid_idx is not None:
                            _b_idx = torch.arange(batch_size, device=ode_t_all.device)
                            _dt_seq[_b_idx, last_valid_idx.to(ode_t_all.device)] = _dt_last.squeeze(1)
                        else:
                            _dt_seq[:, -1:] = _dt_last
                        target_dt = _dt_seq.unsqueeze(-1)
                    else:
                        target_dt = _dt_last.unsqueeze(-1)

        outputs = self.model(
            input_ids=input_ids,
            time_values=model_time_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            time_norm_stats=time_norm_stats,
            normalize_time=model_normalize_time,
            past_time_values=model_past_time_values,
            prev_input_ids=prev_input_ids,
            num_loop_steps=num_loop_steps,
            target_dt=target_dt,
            calendar_features=calendar_features,
        )

        hidden_states_all = outputs.last_hidden_state if return_dict else outputs[0]
        h_device = hidden_states_all.device
        if last_valid_idx is not None:
            batch_indices = torch.arange(batch_size, device=h_device)
            hidden_states_last = hidden_states_all[batch_indices, last_valid_idx.to(h_device), :]
        else:
            hidden_states_last = hidden_states_all[:, -1, :]

        direct_predictions = None
        direct_all = None
        if self.direct_head is not None:
            if (
                labels is not None
                and labels.dim() >= 2
                and labels.shape[1] == hidden_states_all.shape[1]
                and labels.shape[1] > 1
            ):
                direct_all = self.direct_head(hidden_states_all)
                direct_predictions = direct_all
            else:
                direct_predictions = self.direct_head(hidden_states_last)

        can_run_ode = (
            self.use_terminal_ode
            and self.ode_extrapolation_block is not None
            and ode_t_all is not None
        )
        is_dense_ode = (
            can_run_ode
            and ode_t_next is not None
            and ode_t_next.dim() == 2
            and ode_t_next.shape[1] == q_len
            and q_len > 1
        )
        is_terminal_ode = (
            (not is_dense_ode)
            and can_run_ode
            and ode_t_next is not None
            and ode_t_last is not None
        )
        is_trajectory_ode = (
            (not is_dense_ode)
            and (not is_terminal_ode)
            and can_run_ode
            and ode_t_future is not None
            and ode_t_last is not None
        )

        n_jump = 0
        jump_b = jump_k = None
        h_jump = t0_jump = t1_jump = None
        if (
            can_run_ode
            and jump_anchor_indices is not None
            and ode_t_jump is not None
            and jump_labels is not None
        ):
            anchor_idx = jump_anchor_indices.to(device=h_device, dtype=torch.long)
            K = anchor_idx.shape[1]
            if jump_loss_masks is not None:
                jlm = jump_loss_masks.to(device=h_device)
                jump_active = jlm.any(dim=-1) if jlm.dim() == 3 else (jlm > 0)
            else:
                jump_active = torch.ones((batch_size, K), dtype=torch.bool, device=h_device)
            jump_active = jump_active & (anchor_idx >= 0) & (anchor_idx < q_len)
            jump_b, jump_k = torch.where(jump_active)
            n_jump = int(jump_b.numel())
            if n_jump > 0:
                jump_a = anchor_idx[jump_b, jump_k]
                h_jump = hidden_states_all[jump_b, jump_a]
                t0_jump = ode_t_all.to(device=h_device)[jump_b, jump_a]
                t1_jump = ode_t_jump.to(device=h_device)[jump_b, jump_k]

        n_traj = 0
        traj_b = traj_m = None
        h_traj = t0_traj = t1_traj = None
        if (
            can_run_ode
            and traj_anchor_indices is not None
            and ode_t_traj is not None
            and traj_labels is not None
        ):
            t_anc_idx = traj_anchor_indices.to(device=h_device, dtype=torch.long)
            M_traj = t_anc_idx.shape[1]
            if traj_loss_masks is not None:
                tlm = traj_loss_masks.to(device=h_device)
                traj_active = (tlm > 0).any(dim=-1)
            else:
                traj_active = torch.ones((batch_size, M_traj), dtype=torch.bool, device=h_device)
            traj_active = traj_active & (t_anc_idx >= 0) & (t_anc_idx < q_len)
            traj_b, traj_m = torch.where(traj_active)
            n_traj = int(traj_b.numel())
            if n_traj > 0:
                traj_a = t_anc_idx[traj_b, traj_m]
                h_traj = hidden_states_all[traj_b, traj_a]
                t0_traj = ode_t_all.to(device=h_device)[traj_b, traj_a]
                t1_traj = ode_t_traj.to(device=h_device)[traj_b, traj_m]

        ode_applied = False
        h_jump_out = None
        h_traj_out = None

        if is_dense_ode:
            dense_active = torch.ones((batch_size, q_len), dtype=torch.bool, device=h_device)
            if cur_attn_mask is not None:
                dense_active = dense_active & (cur_attn_mask.to(device=h_device) > 0)
            if loss_masks is not None and loss_masks.dim() >= 2 and loss_masks.shape[1] == q_len:
                lm_dev = loss_masks.to(device=h_device)
                lm_bool = lm_dev.any(dim=-1) if lm_dev.dim() == 3 else (lm_dev > 0)
                dense_active = dense_active & lm_bool

            dense_b, dense_s = torch.where(dense_active)
            n_dense = int(dense_b.numel())
            hidden_states = hidden_states_all.clone()

            if n_dense > 0 or n_jump > 0:
                if n_dense > 0:
                    h_dense = hidden_states_all[dense_b, dense_s]
                    t0_dense = ode_t_all.to(device=h_device)[dense_b, dense_s]
                    t1_dense = ode_t_next.to(device=h_device)[dense_b, dense_s]
                if n_dense > 0 and n_jump > 0:
                    h_pack = torch.cat([h_dense, h_jump], dim=0)
                    t0_pack = torch.cat([t0_dense, t0_jump], dim=0)
                    t1_pack = torch.cat([t1_dense, t1_jump], dim=0)
                    h_pack_out = self.ode_extrapolation_block(h_N=h_pack, t_N=t0_pack, t_Nplus1=t1_pack)
                    hidden_states[dense_b, dense_s] = h_pack_out[:n_dense]
                    h_jump_out = h_pack_out[n_dense:]
                elif n_dense > 0:
                    hidden_states[dense_b, dense_s] = self.ode_extrapolation_block(
                        h_N=h_dense, t_N=t0_dense, t_Nplus1=t1_dense
                    )
                else:
                    h_jump_out = self.ode_extrapolation_block(h_N=h_jump, t_N=t0_jump, t_Nplus1=t1_jump)
            ode_applied = True

        elif is_terminal_ode:
            t_N_ode = ode_t_last
            t_next_ode = ode_t_next
            if t_N_ode.dim() == 0:
                t_N_ode = t_N_ode.expand(batch_size)
            if t_next_ode.dim() == 0:
                t_next_ode = t_next_ode.expand(batch_size)
            if t_N_ode.dim() == 2:
                t_N_ode = t_N_ode.squeeze(-1)
            if t_next_ode.dim() == 2:
                t_next_ode = t_next_ode.squeeze(-1)
            t_N_ode = t_N_ode.to(device=h_device)
            t_next_ode = t_next_ode.to(device=h_device)

            if n_jump > 0:
                h_pack = torch.cat([hidden_states_last, h_jump], dim=0)
                t0_pack = torch.cat([t_N_ode, t0_jump], dim=0)
                t1_pack = torch.cat([t_next_ode, t1_jump], dim=0)
                h_pack_out = self.ode_extrapolation_block(h_N=h_pack, t_N=t0_pack, t_Nplus1=t1_pack)
                hidden_states_for_head = h_pack_out[:batch_size]
                h_jump_out = h_pack_out[batch_size:]
            else:
                hidden_states_for_head = self.ode_extrapolation_block(
                    h_N=hidden_states_last,
                    t_N=t_N_ode,
                    t_Nplus1=t_next_ode,
                )
            hidden_states = hidden_states_for_head.unsqueeze(1)
            ode_applied = True

        elif is_trajectory_ode:
            t_fut_ode = ode_t_future.to(device=h_device)
            if t_fut_ode.dim() == 1:
                t_fut_ode = t_fut_ode.unsqueeze(1)
            inf_ctx_h = inf_ctx_t = inf_ctx_m = inf_ctx_c = None
            if self.ode_extrapolation_block.context_controller is not None:
                inf_b = torch.arange(batch_size, device=h_device, dtype=torch.long)
                inf_a = (
                    last_valid_idx.to(device=h_device, dtype=torch.long)
                    if last_valid_idx is not None
                    else torch.full((batch_size,), q_len - 1, device=h_device, dtype=torch.long)
                )
                ctx_src_h = hidden_states_all
                ctx_src_t = ode_t_all.to(device=h_device)
                ctx_src_m = cur_attn_mask
                ctx_src_c = calendar_features.to(device=h_device) if calendar_features is not None else None
                if past_ode_ctx_hidden is not None and past_ode_ctx_times is not None:
                    p_len = int(past_ode_ctx_hidden.shape[1])
                    ctx_src_h = torch.cat(
                        [past_ode_ctx_hidden.to(device=h_device, dtype=hidden_states_all.dtype), hidden_states_all],
                        dim=1,
                    )
                    ctx_src_t = torch.cat(
                        [past_ode_ctx_times.to(device=h_device, dtype=ctx_src_t.dtype), ctx_src_t],
                        dim=1,
                    )
                    if ctx_src_c is not None and past_ode_ctx_cal is not None:
                        ctx_src_c = torch.cat(
                            [past_ode_ctx_cal.to(device=h_device, dtype=ctx_src_c.dtype), ctx_src_c],
                            dim=1,
                        )
                    if ctx_src_m is not None and ctx_src_m.dim() == 2 and ctx_src_m.shape[1] == q_len:
                        p_ones = torch.ones((batch_size, p_len), device=ctx_src_m.device, dtype=ctx_src_m.dtype)
                        ctx_src_m = torch.cat([p_ones, ctx_src_m], dim=1)
                    inf_a = inf_a + p_len
                max_ctx_len = int(self.ode_extrapolation_block.context_query_len)
                if ctx_src_c is not None:
                    inf_ctx_h, inf_ctx_t, inf_ctx_m, inf_ctx_c = self._extract_causal_context(
                        ctx_src_h, ctx_src_t, ctx_src_m, inf_b, inf_a, max_ctx_len, cal_all=ctx_src_c,
                    )
                else:
                    inf_ctx_h, inf_ctx_t, inf_ctx_m = self._extract_causal_context(
                        ctx_src_h, ctx_src_t, ctx_src_m, inf_b, inf_a, max_ctx_len,
                    )
                if use_cache:
                    ode_ctx_hidden_out = ctx_src_h[:, -max_ctx_len:].detach()
                    ode_ctx_times_out = ctx_src_t[:, -max_ctx_len:].detach()
                    if ctx_src_c is not None:
                        ode_ctx_cal_out = ctx_src_c[:, -max_ctx_len:].detach()
            inf_q_cal = future_calendar_features.to(device=h_device) if future_calendar_features is not None else None
            hidden_states = self.ode_extrapolation_block.forward_trajectory(
                h_N=hidden_states_last,
                t_N=ode_t_last.to(device=h_device),
                t_targets=t_fut_ode,
                ctx_hidden=inf_ctx_h,
                ctx_times=inf_ctx_t,
                ctx_mask=inf_ctx_m,
                q_cal=inf_q_cal,
                ctx_cal=inf_ctx_c,
            )
            ode_applied = True

        else:
            if n_jump > 0:
                h_jump_out = self.ode_extrapolation_block(h_N=h_jump, t_N=t0_jump, t_Nplus1=t1_jump)
            elif self.training and self.use_terminal_ode and next_target_time_values is None:
                warnings.warn(
                    "use_terminal_ode=True but next_target_time_values not provided during training. ODE skipped."
                )

            if (
                labels is not None
                and labels.dim() >= 2
                and labels.shape[1] == hidden_states_all.shape[1]
                and labels.shape[1] > 1
            ):
                hidden_states = hidden_states_all
            elif future_time_values is not None and labels is None:
                k_fut = future_time_values.shape[1] if future_time_values.dim() == 2 else 1
                hidden_states = hidden_states_last.unsqueeze(1).expand(-1, k_fut, -1)
            else:
                hidden_states = hidden_states_last.unsqueeze(1)

        tr_q_cal = None
        if n_traj > 0:
            tr_ctx_h = tr_ctx_t = tr_ctx_m = tr_ctx_c = None
            if traj_calendar_features is not None:
                tr_q_cal = traj_calendar_features.to(device=h_device)[traj_b, traj_m]
            if self.ode_extrapolation_block.context_controller is not None:
                if calendar_features is not None:
                    tr_ctx_h, tr_ctx_t, tr_ctx_m, tr_ctx_c = self._extract_causal_context(
                        hidden_states_all, ode_t_all, cur_attn_mask, traj_b, traj_a,
                        self.ode_extrapolation_block.context_query_len, cal_all=calendar_features,
                    )
                else:
                    tr_ctx_h, tr_ctx_t, tr_ctx_m = self._extract_causal_context(
                        hidden_states_all, ode_t_all, cur_attn_mask, traj_b, traj_a,
                        self.ode_extrapolation_block.context_query_len,
                    )
            h_traj_out = self.ode_extrapolation_block.forward_trajectory(
                h_N=h_traj,
                t_N=t0_traj,
                t_targets=t1_traj,
                ctx_hidden=tr_ctx_h,
                ctx_times=tr_ctx_t,
                ctx_mask=tr_ctx_m,
                q_cal=tr_q_cal,
                ctx_cal=tr_ctx_c,
            )

        predictions = None
        quantile_predictions = None
        scale_predictions = None
        loss = None
        aux_loss = None
        loss_components = {}

        if labels is not None:
            ar_loss = 0.0
            for head_idx, (lm_head, horizon_length) in enumerate(zip(self.lm_heads, self.config.horizon_lengths)):
                one_predictions = lm_head(hidden_states)
                one_quantiles = (
                    self.quantile_spread_heads[head_idx](hidden_states, one_predictions)
                    if self.quantile_spread_heads is not None
                    else None
                )
                one_scales = (
                    self.scale_heads[head_idx](hidden_states)
                    if self.scale_heads is not None
                    else None
                )
                one_loss = self._compute_head_loss(
                    predictions=one_predictions,
                    labels=labels,
                    loss_masks=loss_masks,
                    horizon_length=horizon_length,
                    quantile_predictions=one_quantiles,
                    scale_predictions=one_scales,
                )
                ar_loss = ar_loss + one_loss
                if predictions is None:
                    predictions = one_predictions
                    quantile_predictions = one_quantiles
                    scale_predictions = one_scales
            loss = ar_loss / len(self.config.horizon_lengths)
            if self.training:
                loss_components["loss_ar"] = loss.detach()

            jump_weight = float(getattr(self.config, "ode_jump_loss_weight", 0.5))
            if h_jump_out is not None and n_jump > 0 and jump_weight > 0.0:
                h_jump_seq = h_jump_out.unsqueeze(1)
                jump_labels_t = jump_labels.to(device=h_device)
                if jump_labels_t.dim() == 2:
                    jump_labels_t = jump_labels_t.unsqueeze(-1)
                jump_y_flat = jump_labels_t[jump_b, jump_k].unsqueeze(1)

                h1_idx = self.config.horizon_lengths.index(1) if 1 in self.config.horizon_lengths else 0
                h1_len = self.config.horizon_lengths[h1_idx]
                jump_mask = (
                    torch.ones((n_jump, 1, 1), device=h_device, dtype=torch.float32)
                    if h1_len > 1
                    else None
                )

                jump_pred = self.lm_heads[h1_idx](h_jump_seq)
                jump_q = (
                    self.quantile_spread_heads[h1_idx](h_jump_seq, jump_pred)
                    if self.quantile_spread_heads is not None
                    else None
                )
                jump_s = (
                    self.scale_heads[h1_idx](h_jump_seq)
                    if self.scale_heads is not None
                    else None
                )
                jump_loss = self._compute_head_loss(
                    predictions=jump_pred,
                    labels=jump_y_flat,
                    loss_masks=jump_mask,
                    horizon_length=h1_len,
                    quantile_predictions=jump_q,
                    scale_predictions=jump_s,
                )
                loss = loss + jump_weight * jump_loss
                if self.training:
                    loss_components["loss_jump"] = jump_loss.detach()

            traj_weight = float(getattr(self.config, "ode_traj_loss_weight", 1.0))
            if h_traj_out is not None and n_traj > 0 and traj_weight > 0.0:
                traj_labels_t = traj_labels.to(device=h_device)[traj_b, traj_m]
                traj_mask_t = (
                    traj_loss_masks.to(device=h_device)[traj_b, traj_m]
                    if traj_loss_masks is not None
                    else None
                )
                h1_idx = self.config.horizon_lengths.index(1) if 1 in self.config.horizon_lengths else 0
                h1_len = self.config.horizon_lengths[h1_idx]
                traj_pred = self.lm_heads[h1_idx](h_traj_out)
                traj_q = (
                    self.quantile_spread_heads[h1_idx](h_traj_out, traj_pred)
                    if self.quantile_spread_heads is not None
                    else None
                )
                traj_s = (
                    self.scale_heads[h1_idx](h_traj_out)
                    if self.scale_heads is not None
                    else None
                )
                traj_loss = self._compute_head_loss(
                    predictions=traj_pred,
                    labels=traj_labels_t,
                    loss_masks=traj_mask_t,
                    horizon_length=h1_len,
                    quantile_predictions=traj_q,
                    scale_predictions=traj_s,
                )
                loss = loss + traj_weight * traj_loss
                if self.training:
                    loss_components["loss_traj"] = traj_loss.detach()
                slope_w = float(getattr(self.config, "ode_traj_slope_weight", 0.0))
                if slope_w > 0.0:
                    s_loss = self._compute_traj_slope_loss(traj_pred, traj_labels_t, traj_mask_t, t1_traj)
                    if s_loss is not None:
                        loss = loss + slope_w * s_loss
                        if self.training:
                            loss_components["loss_slope"] = s_loss.detach()
                fft_w = float(getattr(self.config, "ode_traj_fft_weight", 0.0))
                if fft_w > 0.0:
                    f_loss = self._compute_traj_fft_loss(traj_pred, traj_labels_t, traj_mask_t, t1_traj)
                    if f_loss is not None:
                        loss = loss + fft_w * f_loss
                        if self.training:
                            loss_components["loss_fft"] = f_loss.detach()

                K_blk = int(getattr(self.config, "block_rollout_steps", 0))
                blk_w = float(getattr(self.config, "block_rollout_weight", 0.5))
                if K_blk > 0 and bool(getattr(self.config, "block_rollout_multiscale", False)):
                    _cands = [k for k in (16, 24, 32, 48) if k <= K_blk and 2 * k <= h_traj_out.shape[1]]
                    if _cands:
                        K_blk = _cands[int(torch.randint(0, len(_cands), (1,)).item())]
                if (
                    self.training
                    and K_blk > 0
                    and blk_w > 0.0
                    and input_ids is not None
                    and h_traj_out.shape[1] >= 2 * K_blk
                    and traj_mask_t is not None
                ):
                    m0_mask = (traj_m == 0) & (traj_mask_t[:, : 2 * K_blk].sum(dim=-1) >= (2 * K_blk - 1e-4))
                    sel_idx = torch.where(m0_mask)[0]
                    if sel_idx.numel() > 0:
                        b_sel = traj_b[sel_idx]
                        a_sel = t_anc_idx[b_sel, 0]
                        pred_b1 = traj_pred[sel_idx, :K_blk, :].detach()
                        if pred_b1.dim() == 2:
                            pred_b1 = pred_b1.unsqueeze(-1)
                        in_3d = input_ids if input_ids.dim() == 3 else input_ids.unsqueeze(-1)
                        in_3d = in_3d.to(device=h_device, dtype=pred_b1.dtype)
                        pred_b1 = pred_b1[..., : in_3d.shape[-1]]
                        t_all_f = ode_t_all.to(device=h_device, dtype=torch.float32)
                        t_traj_f = t1_traj[sel_idx].to(device=h_device, dtype=torch.float32)

                        ctx_cap = min(512, max(256, int(getattr(self.config, "ode_context_query_len", 256))))
                        B_sub = int(sel_idx.numel())
                        ctx_lens = (a_sel + 1).clamp(max=ctx_cap)
                        max_blk2_len = int(ctx_lens.max().item()) + K_blk

                        blk2_in = in_3d.new_zeros((B_sub, max_blk2_len, in_3d.shape[-1]))
                        blk2_t = t_all_f.new_zeros((B_sub, max_blk2_len))
                        blk2_mask = torch.zeros((B_sub, max_blk2_len), dtype=torch.long, device=h_device)
                        blk2_tdt = t_all_f.new_zeros((B_sub, max_blk2_len, 1)) if self.model.target_dt_proj is not None else None
                        blk2_cal = None
                        t_cal_sel = None
                        if calendar_features is not None and tr_q_cal is not None:
                            cal_all_dev = calendar_features.to(device=h_device, dtype=torch.float32)
                            t_cal_sel = tr_q_cal[sel_idx].to(device=h_device, dtype=torch.float32)
                            blk2_cal = cal_all_dev.new_zeros((B_sub, max_blk2_len, cal_all_dev.shape[-1]))
                        blk2_last_pos = torch.zeros((B_sub,), dtype=torch.long, device=h_device)

                        for si in range(B_sub):
                            bi = int(b_sel[si].item())
                            ai = int(a_sel[si].item())
                            cl = int(ctx_lens[si].item())
                            st = ai + 1 - cl
                            tot_l = cl + K_blk
                            ctx_slice = in_3d[bi, st : ai + 1]
                            blk2_in[si, :cl] = ctx_slice
                            ctx_scale = ctx_slice.abs().amax().clamp(min=1.0, max=20.0)
                            safe_bound = (ctx_scale * 2.5 + 4.0).clamp(max=25.0)
                            pred_safe = torch.nan_to_num(pred_b1[si], nan=0.0, posinf=safe_bound, neginf=-safe_bound)
                            blk2_in[si, cl:tot_l] = pred_safe.clamp(min=-safe_bound, max=safe_bound)
                            blk2_t[si, :cl] = t_all_f[bi, st : ai + 1]
                            blk2_t[si, cl:tot_l] = t_traj_f[si, :K_blk]
                            if blk2_cal is not None:
                                blk2_cal[si, :cl] = cal_all_dev[bi, st : ai + 1]
                                blk2_cal[si, cl:tot_l] = t_cal_sel[si, :K_blk]
                            blk2_mask[si, :tot_l] = 1
                            blk2_last_pos[si] = tot_l - 1
                            if blk2_tdt is not None:
                                if tot_l > 1:
                                    blk2_tdt[si, : tot_l - 1, 0] = (blk2_t[si, 1:tot_l] - blk2_t[si, : tot_l - 1]).clamp(min=0.0)
                                blk2_tdt[si, tot_l - 1, 0] = (t_traj_f[si, K_blk] - blk2_t[si, tot_l - 1]).clamp(min=0.0)

                        blk2_out = self.model(
                            input_ids=blk2_in.to(dtype=in_3d.dtype),
                            time_values=blk2_t,
                            attention_mask=blk2_mask,
                            use_cache=False,
                            normalize_time=False,
                            num_loop_steps=num_loop_steps,
                            target_dt=blk2_tdt,
                            calendar_features=blk2_cal,
                            return_dict=True,
                        )
                        blk2_hs = blk2_out.last_hidden_state
                        h_blk2_anchor = blk2_hs[torch.arange(B_sub, device=h_device), blk2_last_pos]
                        t0_blk2 = t_traj_f[:, K_blk - 1]
                        t1_blk2 = t_traj_f[:, K_blk : 2 * K_blk]
                        b2_ctx_h = b2_ctx_t = b2_ctx_m = b2_ctx_c = None
                        if self.ode_extrapolation_block.context_controller is not None:
                            b2_b = torch.arange(B_sub, device=h_device, dtype=torch.long)
                            if blk2_cal is not None:
                                b2_ctx_h, b2_ctx_t, b2_ctx_m, b2_ctx_c = self._extract_causal_context(
                                    blk2_hs, blk2_t, blk2_mask, b2_b, blk2_last_pos,
                                    self.ode_extrapolation_block.context_query_len, cal_all=blk2_cal,
                                )
                            else:
                                b2_ctx_h, b2_ctx_t, b2_ctx_m = self._extract_causal_context(
                                    blk2_hs, blk2_t, blk2_mask, b2_b, blk2_last_pos,
                                    self.ode_extrapolation_block.context_query_len,
                                )
                        b2_q_cal = t_cal_sel[:, K_blk : 2 * K_blk] if t_cal_sel is not None else None
                        h_blk2_out = self.ode_extrapolation_block.forward_trajectory(
                            h_N=h_blk2_anchor,
                            t_N=t0_blk2,
                            t_targets=t1_blk2,
                            ctx_hidden=b2_ctx_h,
                            ctx_times=b2_ctx_t,
                            ctx_mask=b2_ctx_m,
                            q_cal=b2_q_cal,
                            ctx_cal=b2_ctx_c,
                        )
                        blk2_pred = self.lm_heads[h1_idx](h_blk2_out)
                        blk2_q = (
                            self.quantile_spread_heads[h1_idx](h_blk2_out, blk2_pred)
                            if self.quantile_spread_heads is not None
                            else None
                        )
                        blk2_s = (
                            self.scale_heads[h1_idx](h_blk2_out)
                            if self.scale_heads is not None
                            else None
                        )
                        blk2_lbl = traj_labels_t[sel_idx, K_blk : 2 * K_blk]
                        blk2_msk = traj_mask_t[sel_idx, K_blk : 2 * K_blk]
                        blk2_loss = self._compute_head_loss(
                            predictions=blk2_pred,
                            labels=blk2_lbl,
                            loss_masks=blk2_msk,
                            horizon_length=h1_len,
                            quantile_predictions=blk2_q,
                            scale_predictions=blk2_s,
                        )
                        loss = loss + blk_w * blk2_loss
                        if self.training:
                            loss_components["loss_rollout"] = blk2_loss.detach()
                        slope_w = float(getattr(self.config, "ode_traj_slope_weight", 0.0))
                        if slope_w > 0.0:
                            b2_sl = self._compute_traj_slope_loss(blk2_pred, blk2_lbl, blk2_msk, t1_blk2)
                            if b2_sl is not None:
                                loss = loss + (blk_w * slope_w) * b2_sl

            if direct_all is not None:
                direct_weight = float(getattr(self.config, "direct_loss_weight", 1.0))
                if direct_weight > 0.0:
                    direct_masks = loss_masks
                    if direct_masks is None:
                        direct_masks = torch.ones(labels.shape[:2], device=direct_all.device, dtype=torch.float32)
                    direct_loss = self.calc_ar_loss(direct_all, labels, direct_masks, self.direct_horizon_length)
                    loss = loss + direct_weight * direct_loss
                    if self.training:
                        loss_components["loss_direct"] = direct_loss.detach()

            if self.apply_aux_loss:
                router_logits = outputs.router_logits if return_dict else outputs[-1]

                temporal_aux_loss = load_balancing_loss_func(
                    router_logits,
                    top_k=self.num_experts_per_tok,
                    num_experts=self.config.num_experts,
                    attention_mask=attention_mask,
                )
                if isinstance(temporal_aux_loss, torch.Tensor):
                    aux_loss = temporal_aux_loss.to(loss.device)
                    loss = loss + self.router_aux_loss_factor * aux_loss
                    if self.training:
                        loss_components["loss_aux"] = aux_loss.detach()
        else:
            if max_horizon_length is None:
                horizon_length = self.config.horizon_lengths[0]
                max_horizon_length = horizon_length
            else:
                horizon_length = self.config.horizon_lengths[0]
                for h in self.config.horizon_lengths[1:]:
                    if h > max_horizon_length:
                        break
                    else:
                        horizon_length = h
            head_idx = self.horizon_length_map[horizon_length]
            lm_head = self.lm_heads[head_idx]
            predictions = lm_head(hidden_states)
            if self.quantile_spread_heads is not None:
                quantile_predictions = self.quantile_spread_heads[head_idx](hidden_states, predictions)
            if self.scale_heads is not None:
                scale_predictions = self.scale_heads[head_idx](hidden_states)
            if horizon_length > max_horizon_length:
                cut = self.config.input_size * max_horizon_length
                predictions = predictions[:, :, :cut]
                if quantile_predictions is not None:
                    quantile_predictions = quantile_predictions[:, :, :cut, :]
                if scale_predictions is not None:
                    scale_predictions = scale_predictions[:, :, :cut]

        if self.training and loss_components:
            self._last_loss_metrics = loss_components

        if not return_dict:
            output = (predictions,) + outputs[1:]
            return (loss, aux_loss) + output if loss is not None else output

        return MIRACausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=predictions,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            quantile_predictions=quantile_predictions,
            scale_predictions=scale_predictions,
            direct_predictions=direct_predictions,
            ode_ctx_hidden=ode_ctx_hidden_out,
            ode_ctx_times=ode_ctx_times_out,
            ode_ctx_cal=ode_ctx_cal_out,
        )

    def _prepare_targets_and_masks(self, predictions, labels, loss_masks, horizon_length):
        if len(labels.shape) == 2:
            labels = labels.unsqueeze(dim=-1)
        labels = labels.to(predictions.device)
        if loss_masks is not None:
            if len(loss_masks.shape) == 2:
                loss_masks = loss_masks.unsqueeze(dim=-1)
            loss_masks = loss_masks.to(predictions.device)

        if horizon_length > 1:
            batch_size, seq_len, _ = predictions.shape
            shift_predictions = predictions.view(batch_size, seq_len, horizon_length, -1)

            labels_pad = F.pad(labels.transpose(-1, -2), (0, horizon_length - 1), mode='constant', value=0)
            shift_labels = labels_pad.unfold(dimension=-1, size=horizon_length, step=1).permute(0, 2, 3, 1)

            if loss_masks is not None:
                lm_pad = F.pad(loss_masks.transpose(-1, -2), (0, horizon_length - 1), mode='constant', value=0)
                shift_masks = lm_pad.unfold(dimension=-1, size=horizon_length, step=1).permute(0, 2, 3, 1)
            else:
                shift_masks = None
        else:
            shift_predictions = predictions
            shift_labels = labels
            shift_masks = loss_masks

        return shift_predictions, shift_labels, shift_masks

    @staticmethod
    def _masked_mean(losses: torch.Tensor, loss_masks: Optional[torch.Tensor]) -> torch.Tensor:
        if loss_masks is not None:
            mask_f = loss_masks.to(device=losses.device, dtype=losses.dtype)
            if mask_f.shape != losses.shape:
                mask_f = mask_f.expand_as(losses)
            return (losses * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        return torch.mean(losses)

    def _compute_head_loss(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        loss_masks: Optional[torch.Tensor],
        horizon_length: int,
        quantile_predictions: Optional[torch.Tensor] = None,
        scale_predictions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.loss_type == "quantile" and quantile_predictions is not None:
            shift_preds, shift_labels, shift_masks = self._prepare_targets_and_masks(
                predictions, labels, loss_masks, horizon_length
            )
            q_preds = quantile_predictions
            if horizon_length > 1:
                bsz, seq_len = shift_preds.shape[0], shift_preds.shape[1]
                q_preds = q_preds.view(bsz, seq_len, horizon_length, -1, q_preds.shape[-1])
            q_levels = torch.tensor(
                self.config.quantiles, device=q_preds.device, dtype=torch.float32
            )
            view_shape = [1] * shift_labels.dim() + [len(self.config.quantiles)]
            q_levels = q_levels.view(*view_shape)
            err = shift_labels.to(torch.float32).unsqueeze(-1) - q_preds.to(torch.float32)
            pinball = torch.maximum(q_levels * err, (q_levels - 1.0) * err).mean(dim=-1)
            loss = self._masked_mean(pinball, shift_masks)
            aux_w = float(getattr(self.config, "quantile_huber_weight", 0.2))
            if aux_w > 0.0:
                huber = self.loss_function(shift_preds.to(torch.float32), shift_labels.to(torch.float32))
                loss = loss + aux_w * self._masked_mean(huber, shift_masks)
            return loss

        if self.loss_type == "gaussian_nll" and scale_predictions is not None:
            shift_mu, shift_labels, shift_masks = self._prepare_targets_and_masks(
                predictions, labels, loss_masks, horizon_length
            )
            shift_sigma = scale_predictions
            if horizon_length > 1:
                bsz, seq_len = shift_mu.shape[0], shift_mu.shape[1]
                shift_sigma = shift_sigma.view(bsz, seq_len, horizon_length, -1)
            sigma_f = shift_sigma.to(torch.float32).clamp(min=self.config.nll_min_sigma)
            diff = shift_labels.to(torch.float32) - shift_mu.to(torch.float32)
            nll = 0.5 * ((diff / sigma_f).pow(2) + 2.0 * torch.log(sigma_f))
            loss = self._masked_mean(nll, shift_masks)
            aux_w = float(getattr(self.config, "nll_huber_weight", 0.2))
            if aux_w > 0.0:
                huber = self.loss_function(shift_mu.to(torch.float32), shift_labels.to(torch.float32))
                loss = loss + aux_w * self._masked_mean(huber, shift_masks)
            return loss

        return self.calc_ar_loss(predictions, labels, loss_masks, horizon_length)

    def calc_ar_loss(self, predictions, labels, loss_masks, horizon_length):
        shift_predictions, shift_labels, shift_masks = self._prepare_targets_and_masks(
            predictions, labels, loss_masks, horizon_length
        )
        losses = self.loss_function(shift_predictions, shift_labels)
        return self._masked_mean(losses, shift_masks)

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.FloatTensor,
        time_values: Optional[torch.FloatTensor] = None,
        next_target_time_values: Optional[torch.FloatTensor] = None,
        future_time_values: Optional[torch.FloatTensor] = None,
        time_step: Optional[torch.FloatTensor] = None,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        **kwargs,
    ):
        past_time_values = None
        prev_input_ids = None

        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                if isinstance(past_key_values, DynamicCache):
                    past_length = getattr(past_key_values, "seen_tokens", cache_length)
                else:
                    past_length = cache_length
                max_cache_length = (
                    past_key_values.get_max_length()
                    if hasattr(past_key_values, "get_max_length")
                    else None
                )
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                keep_len = attention_mask.shape[1] - past_length
                if input_ids.shape[1] > keep_len:
                    prev_input_ids = input_ids[:, -keep_len - 1 : -keep_len]
                input_ids = input_ids[:, -keep_len:]
                if time_values is not None and time_values.shape[1] > keep_len:
                    past_time_values = time_values[:, :-keep_len]
                    time_values = time_values[:, -keep_len:]

            elif past_length < input_ids.shape[1]:
                if past_length > 0:
                    prev_input_ids = input_ids[:, past_length - 1 : past_length]
                input_ids = input_ids[:, past_length:]
                if time_values is not None and time_values.shape[1] > past_length:
                    if past_length > 0:
                        past_time_values = time_values[:, :past_length]
                    time_values = time_values[:, past_length:]
            if (
                max_cache_length is not None
                and attention_mask is not None
                and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values is not None:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        if getattr(self.config, "time_aware_rotary", False):
            if time_values is None:
                raise ValueError(
                    "`time_values` is required for CT-RoPE during generation."
                )

            if time_values.shape[1] != input_ids.shape[1]:
                if time_values.shape[1] > input_ids.shape[1]:
                    if past_time_values is None:
                        past_time_values = time_values[:, :-input_ids.shape[1]]
                    time_values = time_values[:, -input_ids.shape[1]:]
                else:
                    raise ValueError(
                        f"time_values length ({time_values.shape[1]}) is shorter than "
                        f"input_ids length ({input_ids.shape[1]})."
                    )

        model_inputs["time_values"] = time_values

        if next_target_time_values is not None:
            if next_target_time_values.dim() == 1:
                next_target_time_values = next_target_time_values.unsqueeze(1)
            elif next_target_time_values.dim() == 2 and next_target_time_values.shape[1] != 1:
                next_target_time_values = next_target_time_values[:, -1:]
        else:
            if time_values is not None and self.use_terminal_ode:
                step = time_step if time_step is not None else getattr(self, "_internal_time_step", None)
                if step is None and time_values.shape[1] > 1:
                    time_diffs = time_values[:, 1:] - time_values[:, :-1]
                    step = time_diffs.mean(dim=1, keepdim=True)
                elif step is None and past_time_values is not None and past_time_values.shape[1] > 0:
                    step = (time_values[:, -1:] - past_time_values[:, -1:]).clamp(min=1e-4)
                elif step is None:
                    step = torch.ones(time_values.shape[0], 1, device=time_values.device, dtype=time_values.dtype)
                elif not isinstance(step, torch.Tensor):
                    step = torch.full((time_values.shape[0], 1), float(step), device=time_values.device, dtype=time_values.dtype)

                next_target_time_values = time_values[:, -1:] + step.to(device=time_values.device, dtype=time_values.dtype)

        model_inputs["next_target_time_values"] = next_target_time_values

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "time_norm_stats": kwargs.get("time_norm_stats"),
                "normalize_time": kwargs.get("normalize_time", True),
                "past_time_values": past_time_values,
                "prev_input_ids": prev_input_ids,
            }
        )
        if "num_loop_steps" in kwargs and kwargs["num_loop_steps"] is not None:
            model_inputs["num_loop_steps"] = kwargs["num_loop_steps"]

        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        if isinstance(past_key_values, Cache):
            if hasattr(past_key_values, "batch_select_indices"):
                past_key_values.batch_select_indices(beam_idx)
            elif hasattr(past_key_values, "reorder_cache"):
                past_key_values.reorder_cache(beam_idx)
            if hasattr(past_key_values, "_mira_past_time_values") and past_key_values._mira_past_time_values is not None:
                pt = past_key_values._mira_past_time_values
                past_key_values._mira_past_time_values = pt.index_select(0, beam_idx.to(pt.device))
            if hasattr(past_key_values, "_mira_last_input_ids") and past_key_values._mira_last_input_ids is not None:
                pi = past_key_values._mira_last_input_ids
                past_key_values._mira_last_input_ids = pi.index_select(0, beam_idx.to(pi.device))
            return past_key_values

        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past
