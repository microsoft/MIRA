
from typing import List, Optional
from transformers import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)


class MIRAConfig(PretrainedConfig):
    model_type = "mira"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
            self,
            input_size: int = 1,
            hidden_size: int = 4096,
            intermediate_size: int = 22016,
            horizon_lengths: List[int] = 1,
            num_hidden_layers: int = 32,
            num_attention_heads: int = 32,
            num_key_value_heads: int = None,
            hidden_act: str = "silu",
            num_experts_per_tok: int = 2,
            num_experts: int = 1,
            max_position_embeddings: int = 32768,
            initializer_range: float = 0.02,
            rms_norm_eps: float = 1e-6,
            use_cache: bool = True,
            use_dense: bool = False,
            

            time_aware_rotary: bool = True,
            rope_theta: int = 10000,
            time_scale: float = 1.0,
            time_scale_method: str = "span",
            time_snap: Optional[str] = "decimal",
            time_snap_step: float = 0.1,
            use_input_time_features: bool = False,
            use_input_velocity_feature: bool = True,
            time_feature_dim: int = 64,
            time_feature_num_freqs: int = 16,
            time_velocity_clip: float = 10.0,
            use_local_timescale: bool = False,
            local_timescale_window: int = 16,
            use_time_conditioned_router: bool = False,
            learnable_ctrope_freq: bool = False,
            use_time_decay_bias: bool = False,
            use_additive_time_token: bool = False,
            use_target_dt_conditioning: bool = False,


            use_terminal_ode: bool = True,
            ode_func_type: str = "mlp",
            ode_func_hidden_dims: Optional[List[int]] = None,
            ode_hidden_dim: Optional[int] = None,
            ode_num_freqs: int = 16,
            ode_func_activation: str = "silu",
            ode_solver_method: str = "dopri5",
            ode_num_steps: int = 4,
            ode_solver_atol: float = 1e-6,
            ode_solver_rtol: float = 1e-6,
            ode_func_use_time: bool = True,
            ode_func_spectral_norm: bool = False,
            ode_activation_threshold: float = 1.0,
            ode_jump_loss_weight: float = 0.5,
            ode_traj_horizon: int = 0,
            ode_traj_loss_weight: float = 1.0,
            ode_traj_substeps: int = 1,
            ode_adaptive_substeps: bool = True,
            ode_anchor_residual: bool = True,
            ode_dt_compress_threshold: float = 4.0,
            block_rollout_steps: int = 0,
            block_rollout_weight: float = 0.5,
            ode_harmonic_rank: int = 0,
            ode_context_query_dim: int = 0,
            ode_context_query_len: int = 192,
            ode_context_query_heads: int = 4,
            ode_traj_slope_weight: float = 0.0,
            ode_traj_fft_weight: float = 0.0,
            block_rollout_multiscale: bool = False,
            use_calendar_features: bool = False,
            calendar_feature_dim: int = 12,
            calendar_hidden_dim: int = 128,
            use_calendar_ctx_attn: bool = False,

            direct_horizon_length: int = 0,
            direct_loss_weight: float = 1.0,
            direct_head_hidden_dim: int = 0,

            loss_type: str = "huber",
            quantiles: Optional[List[float]] = None,
            quantile_huber_weight: float = 0.2,
            nll_huber_weight: float = 0.2,
            nll_min_sigma: float = 1e-3,

            num_loop_steps: int = 1,
            loop_start_layer: Optional[int] = None,
            loop_end_layer: Optional[int] = None,
            loop_input_injection: bool = True,
            loop_use_router_embed: bool = True,

            apply_aux_loss: bool = True,
            router_aux_loss_factor: float = 0.02,

            attention_dropout: float = 0.0,
            tie_word_embeddings: bool = False,
            gradient_checkpointing_kwargs: Optional[dict] = None,
            **kwargs,
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        if isinstance(horizon_lengths, int):
            horizon_lengths = [horizon_lengths]
        self.horizon_lengths = horizon_lengths
        self.num_experts_per_tok = num_experts_per_tok
        self.num_experts = num_experts
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.use_dense = use_dense


        if time_scale_method not in ("span", "median_dt"):
            raise ValueError(f"Unsupported time_scale_method: {time_scale_method}. Expected 'span' or 'median_dt'.")
        if isinstance(time_snap, str) and time_snap.lower() == "none":
            time_snap = None
        if time_snap not in (None, "decimal", "integer"):
            raise ValueError(f"Unsupported time_snap: {time_snap}. Expected 'decimal', 'integer', or None/'none'.")
        if float(time_snap_step) <= 0:
            raise ValueError(f"time_snap_step must be positive, got {time_snap_step}.")

        self.rope_theta = rope_theta
        self.time_aware_rotary = time_aware_rotary
        self.time_scale = time_scale
        self.time_scale_method = time_scale_method
        self.time_snap = time_snap
        self.time_snap_step = float(time_snap_step)
        self.use_input_time_features = bool(use_input_time_features)
        self.use_input_velocity_feature = bool(use_input_velocity_feature)
        self.time_feature_dim = int(time_feature_dim)
        self.time_feature_num_freqs = int(time_feature_num_freqs)
        self.time_velocity_clip = float(time_velocity_clip)
        self.use_local_timescale = bool(use_local_timescale)
        if int(local_timescale_window) < 2:
            raise ValueError(f"local_timescale_window must be >= 2, got {local_timescale_window}.")
        self.local_timescale_window = int(local_timescale_window)
        self.use_time_conditioned_router = bool(use_time_conditioned_router)
        self.learnable_ctrope_freq = bool(learnable_ctrope_freq)
        self.use_time_decay_bias = bool(use_time_decay_bias)
        self.use_additive_time_token = bool(use_additive_time_token)
        self.use_target_dt_conditioning = bool(use_target_dt_conditioning)

        if ode_func_type not in ("mlp", "gated_film", "hybrid_film"):
            raise ValueError(
                f"Unsupported ode_func_type: {ode_func_type}. Expected 'mlp', 'gated_film', or 'hybrid_film'."
            )
        if int(ode_num_steps) < 1:
            raise ValueError(f"ode_num_steps must be >= 1, got {ode_num_steps}.")

        self.use_terminal_ode = use_terminal_ode
        self.ode_func_type = ode_func_type
        self.ode_func_hidden_dims = list(ode_func_hidden_dims) if ode_func_hidden_dims is not None else [128, 128]
        self.ode_hidden_dim = int(ode_hidden_dim) if ode_hidden_dim is not None else None
        self.ode_num_freqs = int(ode_num_freqs)
        self.ode_func_activation = ode_func_activation
        self.ode_solver_method = ode_solver_method
        self.ode_num_steps = int(ode_num_steps)
        self.ode_solver_atol = ode_solver_atol
        self.ode_solver_rtol = ode_solver_rtol
        self.ode_func_use_time = ode_func_use_time
        self.ode_func_spectral_norm = ode_func_spectral_norm
        self.ode_activation_threshold = ode_activation_threshold
        if int(ode_traj_horizon) < 0:
            raise ValueError(f"ode_traj_horizon must be >= 0, got {ode_traj_horizon}.")
        if int(ode_traj_substeps) < 1:
            raise ValueError(f"ode_traj_substeps must be >= 1, got {ode_traj_substeps}.")
        self.ode_jump_loss_weight = float(ode_jump_loss_weight)
        self.ode_traj_horizon = int(ode_traj_horizon)
        self.ode_traj_loss_weight = float(ode_traj_loss_weight)
        self.ode_traj_substeps = int(ode_traj_substeps)
        self.ode_adaptive_substeps = bool(ode_adaptive_substeps)
        self.ode_anchor_residual = bool(ode_anchor_residual)
        if float(ode_dt_compress_threshold) <= 0.0:
            raise ValueError(f"ode_dt_compress_threshold must be positive, got {ode_dt_compress_threshold}.")
        self.ode_dt_compress_threshold = float(ode_dt_compress_threshold)
        if int(block_rollout_steps) < 0:
            raise ValueError(f"block_rollout_steps must be >= 0, got {block_rollout_steps}.")
        self.block_rollout_steps = int(block_rollout_steps)
        self.block_rollout_weight = float(block_rollout_weight)
        if int(ode_harmonic_rank) < 0:
            raise ValueError(f"ode_harmonic_rank must be >= 0, got {ode_harmonic_rank}.")
        if int(ode_context_query_dim) < 0:
            raise ValueError(f"ode_context_query_dim must be >= 0, got {ode_context_query_dim}.")
        if int(ode_context_query_len) < 1:
            raise ValueError(f"ode_context_query_len must be >= 1, got {ode_context_query_len}.")
        if int(ode_context_query_heads) < 1:
            raise ValueError(f"ode_context_query_heads must be >= 1, got {ode_context_query_heads}.")
        if int(ode_context_query_dim) > 0 and (int(ode_context_query_dim) % int(ode_context_query_heads) != 0):
            raise ValueError("ode_context_query_dim must be divisible by ode_context_query_heads.")
        self.ode_harmonic_rank = int(ode_harmonic_rank)
        self.ode_context_query_dim = int(ode_context_query_dim)
        self.ode_context_query_len = int(ode_context_query_len)
        self.ode_context_query_heads = int(ode_context_query_heads)
        self.ode_traj_slope_weight = float(ode_traj_slope_weight)
        self.ode_traj_fft_weight = float(ode_traj_fft_weight)
        self.block_rollout_multiscale = bool(block_rollout_multiscale)
        self.use_calendar_features = bool(use_calendar_features)
        self.calendar_feature_dim = int(calendar_feature_dim)
        self.calendar_hidden_dim = int(calendar_hidden_dim)
        self.use_calendar_ctx_attn = bool(use_calendar_ctx_attn)

        if int(direct_horizon_length) < 0:
            raise ValueError(f"direct_horizon_length must be >= 0, got {direct_horizon_length}.")
        self.direct_horizon_length = int(direct_horizon_length)
        self.direct_loss_weight = float(direct_loss_weight)
        self.direct_head_hidden_dim = int(direct_head_hidden_dim)

        if loss_type not in ("huber", "quantile", "gaussian_nll"):
            raise ValueError(f"Unsupported loss_type: {loss_type}. Expected 'huber', 'quantile', or 'gaussian_nll'.")
        self.loss_type = loss_type
        if quantiles is None:
            quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        else:
            quantiles = [float(q) for q in quantiles]
        if self.loss_type == "quantile":
            if len(quantiles) < 2:
                raise ValueError(f"quantiles must contain at least 2 levels, got {quantiles}.")
            if any(q <= 0.0 or q >= 1.0 for q in quantiles):
                raise ValueError(f"All quantiles must lie strictly in (0, 1), got {quantiles}.")
            if sorted(set(quantiles)) != quantiles:
                raise ValueError(f"quantiles must be strictly increasing without duplicates, got {quantiles}.")
            if not any(abs(q - 0.5) < 1e-6 for q in quantiles):
                raise ValueError(f"quantiles must include 0.5 (median) for checkpoint compatibility, got {quantiles}.")
        self.quantiles = quantiles
        self.quantile_huber_weight = float(quantile_huber_weight)
        self.nll_huber_weight = float(nll_huber_weight)
        if float(nll_min_sigma) <= 0.0:
            raise ValueError(f"nll_min_sigma must be positive, got {nll_min_sigma}.")
        self.nll_min_sigma = float(nll_min_sigma)

        if int(num_loop_steps) < 1:
            raise ValueError(f"num_loop_steps must be >= 1, got {num_loop_steps}.")
        self.num_loop_steps = int(num_loop_steps)
        self.loop_start_layer = int(loop_start_layer) if loop_start_layer is not None else None
        self.loop_end_layer = int(loop_end_layer) if loop_end_layer is not None else None
        self.loop_input_injection = bool(loop_input_injection)
        self.loop_use_router_embed = bool(loop_use_router_embed)
        self.get_loop_layer_range()

        if use_dense and apply_aux_loss:
            logger.warning("use_dense=True has no MoE router; disabling apply_aux_loss.")
            apply_aux_loss = False
        self.apply_aux_loss = apply_aux_loss
        self.router_aux_loss_factor = router_aux_loss_factor

        self.attention_dropout = attention_dropout
        self.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs if gradient_checkpointing_kwargs is not None else {"use_reentrant": True}


        assert self.use_dense ^ self.apply_aux_loss, 'Both use_dense and apply_aux_loss cannot be set to True or False at the same time.'

        kwargs.pop('tie_word_embeddings', None)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def get_loop_layer_range(self):
        n_layers = int(self.num_hidden_layers)
        if n_layers >= 3:
            default_start = n_layers // 3
            default_end = n_layers - (n_layers // 3)
        else:
            default_start = 0
            default_end = n_layers

        start = default_start if self.loop_start_layer is None else int(self.loop_start_layer)
        end = default_end if self.loop_end_layer is None else int(self.loop_end_layer)

        if self.loop_start_layer is not None or self.loop_end_layer is not None or self.num_loop_steps > 1:
            if start < 0 or start >= n_layers:
                raise ValueError(
                    f"loop_start_layer must be in [0, {n_layers - 1}], got {start}."
                )
            if end <= 0 or end > n_layers:
                raise ValueError(
                    f"loop_end_layer must be in [1, {n_layers}], got {end}."
                )
            if start >= end:
                raise ValueError(
                    f"loop_start_layer ({start}) must be strictly less than loop_end_layer ({end})."
                )
        return start, end
