# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import argparse
from MIRA.runner import MIRARunner
import re
import os


"""
Our original code 
Checkpoint Detection Utility
"""

PREFIX_CHECKPOINT_DIR = "checkpoint"
_re_checkpoint = re.compile(r"^" + PREFIX_CHECKPOINT_DIR + r"\-(\d+)$")

"""
Part of code from time_moe.main
https://github.com/Time-MoE/Time-MoE
"""

def get_last_checkpoint(folder):
    if not os.path.isdir(folder):
        return None
    content = os.listdir(folder)
    checkpoints = [
        path for path in content
        if _re_checkpoint.search(path) is not None and os.path.isdir(os.path.join(folder, path))
    ]
    if len(checkpoints) == 0:
        return None
    return os.path.join(folder, max(checkpoints, key=lambda x: int(_re_checkpoint.search(x).groups()[0])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', '-d', type=str, help='Path to training data. (Folder contains data files, or data file)')
    parser.add_argument('--model_path', '-m', type=str, default='Maple728/TimeMoE-50M', help='Path to pretrained model. Default: Maple728/TimeMoE-50M')
    parser.add_argument('--output_path', '-o', type=str, default='logs/time_moe')
    parser.add_argument('--max_length', type=int, default=1024)
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='learning rate')
    parser.add_argument('--min_learning_rate', type=float, default=0, help='minimum learning rate')

    parser.add_argument('--train_steps', type=int, default=None, help='number of training steps')
    parser.add_argument('--num_train_epochs', type=float, default=1.0, help='number of training epochs')
    parser.add_argument('--normalization_method', type=str, choices=['none', 'zero', 'max'], default='zero', help='normalization method for sequence')

    parser.add_argument('--seed', type=int, default=9899, help='random seed')
    parser.add_argument('--attn_implementation', type=str, choices=['auto', 'eager', 'flash_attention_2'], default='auto', help='attention implementation')
    
    parser.add_argument('--lr_scheduler_type', type=str, choices=['constant', 'linear', 'cosine', 'constant_with_warmup'], default='linear', help='learning rate scheduler type')
    parser.add_argument('--warmup_ratio', type=float, default=0.0, help='warmup ratio')
    parser.add_argument('--warmup_steps', type=int, default=0, help='warmup steps')
    parser.add_argument('--weight_decay', type=float, default=0.1, help='weight decay')
    
    parser.add_argument('--global_batch_size', type=int, default=16, help='global batch size')
    parser.add_argument('--micro_batch_size', type=int, default=16, help='micro batch size per device')
    
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], type=str, default='fp32', help='precision mode (default: fp32)')
    parser.add_argument('--gradient_checkpointing', action='store_true', help='enable gradient checkpointing')
    parser.add_argument('--deepspeed', type=str, default=None, help='DeepSpeed config file path')

    parser.add_argument('--from_scratch', action='store_true', help='train from scratch')
    parser.add_argument('--save_steps', type=int, default=None, help='number of steps to save model')
    parser.add_argument('--save_strategy', choices=['steps', 'epoch', 'no'], type=str, default='no', help='save strategy')
    parser.add_argument('--save_total_limit', type=int, default=None, help='limit the number of checkpoints')
    parser.add_argument('--save_only_model', action='store_true', help='save only model')

    parser.add_argument('--logging_steps', type=int, default=1, help='number of steps to log')
    parser.add_argument('--evaluation_strategy', choices=['steps', 'epoch', 'no'], type=str, default='no', help='evaluation strategy')
    parser.add_argument('--eval_steps', type=int, default=None, help='number of evaluation steps')

    parser.add_argument('--adam_beta1', type=float, default=0.9, help='adam beta1')
    parser.add_argument('--adam_beta2', type=float, default=0.95, help='adam beta2')
    parser.add_argument('--adam_epsilon', type=float, default=1e-8, help='adam epsilon')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='max gradient norm')
    parser.add_argument('--dataloader_num_workers', type=int, default=4, help='number of workers for dataloader')

    parser.add_argument('--time_aware_dataset', action='store_true', help='Use TimeAwareJSONLDataset and TimeAwareWindowDataset if data is .jsonl.')
    parser.add_argument('--time_normalization_method', type=str, choices=['none', 'standard', 'minmax'], default='none', help='Normalization method for timestamps (if using time_aware_dataset).')
    parser.add_argument('--time_quantize_resolution', type=float, default=None, help='Time quantization resolution (if using time_aware_dataset).')
    parser.add_argument('--time_auto_quantize', action='store_true', help='Automatically infer time quantization resolution (if using time_aware_dataset).')
    parser.add_argument('--data_sample_size', type=int, default=1000, help='Number of samples for inferring time normalization/quantization stats.')
    parser.add_argument('--min_valid_history', type=int, default=1, help='Minimum valid points required in a history window for TimeAwareWindowDataset.')
    parser.add_argument('--allow_short_sequences', action='store_true', help='Use series shorter than max_length + 1 as a single shorter window instead of dropping them (TimeAwareWindowDataset).')
    parser.add_argument('--window_stride', type=int, default=1, help='Stride between candidate window starts within a series. 1 = every start (windows overlap by max_length); max_length = one non-overlapping pass per epoch.')
    parser.add_argument('--time_aware_rotary', action='store_const', const=True, default=None, help='Enable CT-RoPE positional encoding (if omitted, preserves model config default).')
    parser.add_argument('--no_time_aware_rotary', dest='time_aware_rotary', action='store_const', const=False, help='Explicitly disable CT-RoPE and use standard RoPE.')
    parser.add_argument('--time_scale', type=float, default=None, help='Scaling factor α for CT-RoPE time normalization (controls how time is mapped to RoPE index).')

    parser.add_argument('--time_scale_method', type=str, choices=['span', 'median_dt'], default=None, help='Causal time scaling method: span (legacy) or median_dt.')
    parser.add_argument('--time_snap', type=str, choices=['decimal', 'integer', 'none'], default=None, help='Timestamp snapping mode for CT-RoPE: decimal (legacy), integer, or none.')
    parser.add_argument('--time_snap_step', type=float, default=None, help='Grid step when time_snap=decimal.')
    parser.add_argument('--use_input_time_features', action='store_const', const=True, default=None, help='Enable causal input time/velocity feature encoder with zero-init FiLM injection.')
    parser.add_argument('--no_input_time_features', dest='use_input_time_features', action='store_const', const=False, help='Disable causal input time features.')
    parser.add_argument('--use_input_velocity_feature', action='store_const', const=True, default=None, help='Include causal finite-difference velocity in input time features.')
    parser.add_argument('--no_input_velocity_feature', dest='use_input_velocity_feature', action='store_const', const=False, help='Disable velocity feature in input time encoder.')
    parser.add_argument('--time_feature_dim', type=int, default=None, help='Hidden dimension of CausalTimeFeatureEncoder output.')
    parser.add_argument('--time_feature_num_freqs', type=int, default=None, help='Number of learnable Fourier frequencies in CausalTimeFeatureEncoder.')
    parser.add_argument('--time_velocity_clip', type=float, default=None, help='Clipping bound for causal finite-difference velocity feature.')
    parser.add_argument('--use_time_conditioned_router', action='store_const', const=True, default=None, help='Enable zero-init time-conditioned MoE routing bias.')
    parser.add_argument('--no_time_conditioned_router', dest='use_time_conditioned_router', action='store_const', const=False, help='Disable time-conditioned MoE routing.')
    parser.add_argument('--learnable_ctrope_freq', action='store_const', const=True, default=None, help='Enable learnable per-KV-head CT-RoPE frequency scaling.')
    parser.add_argument('--no_learnable_ctrope_freq', dest='learnable_ctrope_freq', action='store_const', const=False, help='Disable learnable CT-RoPE frequencies.')
    parser.add_argument('--use_time_decay_bias', action='store_const', const=True, default=None, help='Enable per-head continuous log-time decay attention bias.')
    parser.add_argument('--no_time_decay_bias', dest='use_time_decay_bias', action='store_const', const=False, help='Disable continuous time-decay attention bias.')
    parser.add_argument('--use_additive_time_token', action='store_const', const=True, default=None, help='Enable zero-init additive Δt/time token in the input embedding (residual-stream time injection).')
    parser.add_argument('--no_additive_time_token', dest='use_additive_time_token', action='store_const', const=False, help='Disable additive time token.')
    parser.add_argument('--use_target_dt_conditioning', action='store_const', const=True, default=None, help='Enable zero-init conditioning of the last query on the normalized forecast gap (t_next - t_last).')
    parser.add_argument('--no_target_dt_conditioning', dest='use_target_dt_conditioning', action='store_const', const=False, help='Disable target-Δt conditioning.')

    parser.add_argument('--use_terminal_ode', action='store_const', const=True, default=None, help='Enable Terminal ODE extrapolation block.')
    parser.add_argument('--no_terminal_ode', dest='use_terminal_ode', action='store_const', const=False, help='Disable Terminal ODE extrapolation block.')
    parser.add_argument('--ode_func_type', type=str, choices=['mlp', 'gated_film', 'hybrid_film'], default=None, help='ODE vector field architecture: mlp (legacy), gated_film, or hybrid_film.')
    parser.add_argument('--ode_hidden_dim', type=int, default=None, help='Hidden width for GatedFiLMODEFunc / HybridFiLMODEFunc residual.')
    parser.add_argument('--ode_num_freqs', type=int, default=None, help='Number of Fourier frequencies for GatedFiLMODEFunc.')
    parser.add_argument('--ode_solver_method', type=str, default=None, help='ODE solver method (built-in: rk4, heun; torchdiffeq: dopri5, etc.).')
    parser.add_argument('--ode_num_steps', type=int, default=None, help='Number of fixed integration steps for built-in rk4/heun ODE solvers.')
    parser.add_argument('--direct_horizon_length', type=int, default=None, help='Enable a direct multi-horizon head emitting the next H values per position (requires --dense_ode_supervision). 0/None = off.')
    parser.add_argument('--direct_loss_weight', type=float, default=None, help='Loss weight of the direct multi-horizon head.')
    parser.add_argument('--direct_head_hidden_dim', type=int, default=None, help='Hidden width of the optional MLP branch in the direct head (0 = linear head).')
    parser.add_argument('--train_direct_head_only', action='store_true', help='Freeze everything except the direct multi-horizon head.')
    parser.add_argument('--ode_jump_loss_weight', type=float, default=None, help='Loss weight for multi-horizon causal jump ODE supervision.')
    parser.add_argument('--ode_traj_anchors', type=int, default=0, help='Number of anchors per window for continuous ODE trajectory rollout loss (0 disables).')
    parser.add_argument('--ode_traj_horizon', type=int, default=0, help='Future step horizon rolled out by Terminal ODE per anchor (0 disables).')
    parser.add_argument('--ode_traj_loss_weight', type=float, default=None, help='Loss weight for continuous ODE trajectory supervision.')
    parser.add_argument('--ode_traj_substeps', type=int, default=None, help='RK4/Heun substeps per trajectory step.')
    parser.add_argument('--no_ode_adaptive_substeps', dest='ode_adaptive_substeps', action='store_const', const=False, default=None, help='Disable adaptive ODE substeps when dt > 1.')
    parser.add_argument('--no_ode_anchor_residual', dest='ode_anchor_residual', action='store_const', const=False, default=None, help='Disable context-anchored projection inside GatedFiLMODEFunc.')
    parser.add_argument('--dense_ode_supervision', action='store_true', help='Supervise all valid positions in each window through the ODE block.')
    parser.add_argument('--ode_num_jump_targets', type=int, default=0, help='Number of multi-horizon causal jump pairs sampled per window (0 disables).')
    parser.add_argument('--ode_max_jump_steps', type=int, default=8, help='Maximum step horizon for sampled multi-horizon jump pairs.')

    parser.add_argument('--loss_type', type=str, choices=['huber', 'quantile', 'gaussian_nll'], default=None, help='Training loss/head type: huber (legacy), quantile, or gaussian_nll.')
    parser.add_argument('--quantiles', type=float, nargs='+', default=None, help='Quantile levels (strictly increasing in (0,1), must include 0.5) when loss_type=quantile.')
    parser.add_argument('--quantile_huber_weight', type=float, default=None, help='Auxiliary median Huber loss weight when loss_type=quantile.')
    parser.add_argument('--nll_huber_weight', type=float, default=None, help='Auxiliary mean Huber loss weight when loss_type=gaussian_nll.')
    parser.add_argument('--nll_min_sigma', type=float, default=None, help='Minimum scale floor for gaussian_nll.')
    parser.add_argument('--aug_drop_prob', type=float, default=0.0, help='Random thinning probability for interior valid observations.')
    parser.add_argument('--aug_drop_prob_max', type=float, default=0.0, help='If > aug_drop_prob, apply 50% clean (p=0) and 50% uniform p in [aug_drop_prob, aug_drop_prob_max].')
    parser.add_argument('--aug_block_mask_prob', type=float, default=0.0, help='Probability of applying contiguous block gap masking per window.')
    parser.add_argument('--aug_block_max_ratio', type=float, default=0.25, help='Maximum fraction of context masked by a contiguous outage block.')
    parser.add_argument('--aug_time_scale_jitter', type=float, default=0.0, help='Log-uniform scale jitter bound s (timestamps multiplied by exp(U(-s, s))).')
    parser.add_argument('--aug_multilen_crop_prob', type=float, default=0.0, help='Probability of causally cropping windows to shorter lengths [36..516] before normalization.')
    parser.add_argument('--aug_traj_skip_prob', type=float, default=0.0, help='Probability of randomly thinning future trajectory query points (step 1..3).')
    parser.add_argument('--causal_traj_norm', action='store_true', default=False, help='Compute window normalization strictly before the final ode_traj_horizon targets and anchor m=0 at the causal boundary.')
    parser.add_argument('--use_calendar_features', action='store_true', default=None, help='Enable optional continuous calendar phase + physical dt_sec side-channel (zero-init, supports ISO strings & Unix timestamps).')
    parser.add_argument('--calendar_hidden_dim', type=int, default=None, help='Hidden dim for optional calendar side-channel MLPs (default 128).')
    parser.add_argument('--use_calendar_ctx_attn', action='store_true', default=None, help='Enable zero-init continuous calendar phase resonance in ODE context-query cross-attention (A2).')
    parser.add_argument('--calendar_dropout_prob', type=float, default=0.0, help='Probability of zeroing calendar features during training so non-calendar inputs remain full-strength.')
    parser.add_argument('--use_local_timescale', action='store_const', const=True, default=None, help='Enable causal trailing local dt ratio feature in CausalTimeFeatureEncoder.')
    parser.add_argument('--local_timescale_window', type=int, default=None, help='Trailing valid interval count for causal local dt (default 16).')
    parser.add_argument('--ode_dt_compress_threshold', type=float, default=None, help='C^1 log-compression threshold for normalized ODE dt (default 4.0).')
    parser.add_argument('--block_rollout_steps', type=int, default=None, help='Enable 2-block self-feeding rollout consistency of K steps during training (0 disables).')
    parser.add_argument('--block_rollout_weight', type=float, default=None, help='Loss weight for 2-block self-feeding rollout consistency.')
    parser.add_argument('--ode_harmonic_rank', type=int, default=None, help='Rank of zero-init skew-symmetric harmonic ODE residual (0 disables).')
    parser.add_argument('--ode_context_query_dim', type=int, default=None, help='Hidden dim of causal continuous-time context-query ODE controller u(t) (0 disables).')
    parser.add_argument('--ode_context_query_len', type=int, default=None, help='Trailing past context length M_ctx for ODE context-query controller (default 192).')
    parser.add_argument('--ode_context_query_heads', type=int, default=None, help='Number of attention heads for ODE context-query controller (default 4).')
    parser.add_argument('--ode_traj_slope_weight', type=float, default=None, help='Loss weight for continuous-time normalized first-derivative slope matching on ODE trajectories.')
    parser.add_argument('--ode_traj_fft_weight', type=float, default=None, help='Loss weight for complex FFT spectral matching on uniform ODE trajectories.')
    parser.add_argument('--block_rollout_multiscale', action='store_const', const=True, default=None, help='Randomly sample K_eff in {16,24,32,48} <= block_rollout_steps per batch.')
    parser.add_argument('--new_module_lr_multiplier', type=float, default=1.0, help='LR multiplier for newly added time/ODE/probabilistic/loop modules.')
    parser.add_argument('--calendar_lr_multiplier', type=float, default=1.0, help='Dedicated LR multiplier ONLY for newly added optional calendar side-channel parameters.')
    parser.add_argument('--freeze_backbone', action='store_true', help='Freeze pretrained backbone weights and train only newly introduced modules.')

    parser.add_argument('--num_loop_steps', type=int, default=None, help='Number of recurrent passes through the middle-layer core (1 disables looping; 2-3 recommended).')
    parser.add_argument('--loop_start_layer', type=int, default=None, help='Inclusive start layer index of the looped middle core (default: middle third).')
    parser.add_argument('--loop_end_layer', type=int, default=None, help='Exclusive end layer index of the looped middle core (default: middle third).')
    parser.add_argument('--loop_input_injection', action='store_const', const=True, default=None, help='Enable anchor input injection (h_init + tanh(gate) * norm(h)) on loop k >= 1.')
    parser.add_argument('--no_loop_input_injection', dest='loop_input_injection', action='store_const', const=False, help='Disable anchor input injection in looped core.')
    parser.add_argument('--loop_use_router_embed', action='store_const', const=True, default=None, help='Enable per-loop-step MoE router bias in looped core layers.')
    parser.add_argument('--no_loop_use_router_embed', dest='loop_use_router_embed', action='store_const', const=False, help='Disable per-loop-step MoE router bias in looped core layers.')


    args = parser.parse_args()

    if args.normalization_method == 'none':
        args.normalization_method = None
    
    if args.time_normalization_method == 'none':
        args.time_normalization_method = None
    
    last_checkpoint = get_last_checkpoint(args.output_path)
    if last_checkpoint is not None:
        print(f"Resuming training from checkpoint: {last_checkpoint}")
    else:
        print("No interrupt checkpoint found. Starting training from scratch.")

    runner = MIRARunner(
        model_path=args.model_path,
        output_path=args.output_path,
        seed=args.seed,
    )

    runner.train_model(
        from_scratch=args.from_scratch,
        max_length=args.max_length,
        data_path=args.data_path,
        normalization_method=args.normalization_method,
        attn_implementation=args.attn_implementation,

        micro_batch_size=args.micro_batch_size,
        global_batch_size=args.global_batch_size,
        
        train_steps=args.train_steps,
        num_train_epochs=args.num_train_epochs,
        
        precision=args.precision,
        evaluation_strategy=args.evaluation_strategy,
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        gradient_checkpointing=args.gradient_checkpointing,
        deepspeed=args.deepspeed,
        logging_steps=args.logging_steps,
        max_grad_norm=args.max_grad_norm,
        dataloader_num_workers=args.dataloader_num_workers,
        save_only_model=args.save_only_model,
        save_total_limit=args.save_total_limit,

        time_aware_dataset=args.time_aware_dataset,
        time_normalization_method=args.time_normalization_method,
        time_quantize_resolution=args.time_quantize_resolution,
        time_auto_quantize=args.time_auto_quantize,
        data_sample_size=args.data_sample_size,
        min_valid_history=args.min_valid_history,
        allow_short_sequences=args.allow_short_sequences,
        window_stride=args.window_stride,
        time_aware_rotary=args.time_aware_rotary,
        time_scale=args.time_scale,
        time_scale_method=args.time_scale_method,
        time_snap=args.time_snap,
        time_snap_step=args.time_snap_step,
        use_input_time_features=args.use_input_time_features,
        use_input_velocity_feature=args.use_input_velocity_feature,
        time_feature_dim=args.time_feature_dim,
        time_feature_num_freqs=args.time_feature_num_freqs,
        time_velocity_clip=args.time_velocity_clip,
        use_time_conditioned_router=args.use_time_conditioned_router,
        learnable_ctrope_freq=args.learnable_ctrope_freq,
        use_time_decay_bias=args.use_time_decay_bias,
        use_additive_time_token=args.use_additive_time_token,
        use_target_dt_conditioning=args.use_target_dt_conditioning,
        use_terminal_ode=args.use_terminal_ode,
        ode_func_type=args.ode_func_type,
        ode_hidden_dim=args.ode_hidden_dim,
        ode_num_freqs=args.ode_num_freqs,
        ode_solver_method=args.ode_solver_method,
        ode_num_steps=args.ode_num_steps,
        ode_jump_loss_weight=args.ode_jump_loss_weight,
        ode_traj_anchors=args.ode_traj_anchors,
        ode_traj_horizon=args.ode_traj_horizon,
        ode_traj_loss_weight=args.ode_traj_loss_weight,
        ode_traj_substeps=args.ode_traj_substeps,
        ode_adaptive_substeps=args.ode_adaptive_substeps,
        ode_anchor_residual=args.ode_anchor_residual,
        direct_horizon_length=args.direct_horizon_length,
        direct_loss_weight=args.direct_loss_weight,
        direct_head_hidden_dim=args.direct_head_hidden_dim,
        train_direct_head_only=args.train_direct_head_only,
        dense_ode_supervision=args.dense_ode_supervision,
        ode_num_jump_targets=args.ode_num_jump_targets,
        ode_max_jump_steps=args.ode_max_jump_steps,
        loss_type=args.loss_type,
        quantiles=args.quantiles,
        quantile_huber_weight=args.quantile_huber_weight,
        nll_huber_weight=args.nll_huber_weight,
        nll_min_sigma=args.nll_min_sigma,
        aug_drop_prob=args.aug_drop_prob,
        aug_drop_prob_max=args.aug_drop_prob_max,
        aug_block_mask_prob=args.aug_block_mask_prob,
        aug_block_max_ratio=args.aug_block_max_ratio,
        aug_time_scale_jitter=args.aug_time_scale_jitter,
        aug_multilen_crop_prob=args.aug_multilen_crop_prob,
        aug_traj_skip_prob=args.aug_traj_skip_prob,
        causal_traj_norm=args.causal_traj_norm,
        use_calendar_features=args.use_calendar_features,
        calendar_hidden_dim=args.calendar_hidden_dim,
        use_calendar_ctx_attn=args.use_calendar_ctx_attn,
        calendar_dropout_prob=args.calendar_dropout_prob,
        use_local_timescale=args.use_local_timescale,
        local_timescale_window=args.local_timescale_window,
        ode_dt_compress_threshold=args.ode_dt_compress_threshold,
        block_rollout_steps=args.block_rollout_steps,
        block_rollout_weight=args.block_rollout_weight,
        ode_harmonic_rank=args.ode_harmonic_rank,
        ode_context_query_dim=args.ode_context_query_dim,
        ode_context_query_len=args.ode_context_query_len,
        ode_context_query_heads=args.ode_context_query_heads,
        ode_traj_slope_weight=args.ode_traj_slope_weight,
        ode_traj_fft_weight=args.ode_traj_fft_weight,
        block_rollout_multiscale=args.block_rollout_multiscale,
        new_module_lr_multiplier=args.new_module_lr_multiplier,
        calendar_lr_multiplier=args.calendar_lr_multiplier,
        freeze_backbone=args.freeze_backbone,
        num_loop_steps=args.num_loop_steps,
        loop_start_layer=args.loop_start_layer,
        loop_end_layer=args.loop_end_layer,
        loop_input_injection=args.loop_input_injection,
        loop_use_router_embed=args.loop_use_router_embed,
        resume_from_checkpoint=last_checkpoint
    )
