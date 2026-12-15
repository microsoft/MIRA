
import os
import math
import random
from functools import reduce
from operator import mul

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler 

from MIRA.datasets.mira_dataset import MIRADataset
from MIRA.datasets.mira_window_dataset import MIRAWindowDataset, TimeAwareWindowDataset
from MIRA.models.modeling_mira import MIRAForPrediction, MIRAConfig
from MIRA.trainer.hf_trainer import MIRATrainingArguments, MIRATrainer
from MIRA.utils.dist_util import get_world_size
from MIRA.utils.log_util import logger, log_in_local_rank_0

from MIRA.datasets.timeawared_dataset import TimeAwareJSONLDataset

from MIRA.datasets.time_utils import time_aware_collate_fn


_MODEL_CONFIG_OVERRIDE_KEYS = (
    "time_aware_rotary",
    "time_scale",
    "time_scale_method",
    "time_snap",
    "time_snap_step",
    "use_input_time_features",
    "use_input_velocity_feature",
    "time_feature_dim",
    "time_feature_num_freqs",
    "time_velocity_clip",
    "use_local_timescale",
    "local_timescale_window",
    "use_time_conditioned_router",
    "learnable_ctrope_freq",
    "use_time_decay_bias",
    "use_additive_time_token",
    "use_target_dt_conditioning",
    "use_terminal_ode",
    "ode_func_type",
    "ode_func_hidden_dims",
    "ode_hidden_dim",
    "ode_num_freqs",
    "ode_solver_method",
    "ode_num_steps",
    "ode_jump_loss_weight",
    "ode_traj_horizon",
    "ode_traj_loss_weight",
    "ode_traj_substeps",
    "ode_adaptive_substeps",
    "ode_anchor_residual",
    "ode_dt_compress_threshold",
    "block_rollout_steps",
    "block_rollout_weight",
    "ode_harmonic_rank",
    "ode_context_query_dim",
    "ode_context_query_len",
    "ode_context_query_heads",
    "ode_traj_slope_weight",
    "ode_traj_fft_weight",
    "block_rollout_multiscale",
    "use_calendar_features",
    "calendar_hidden_dim",
    "use_calendar_ctx_attn",
    "direct_horizon_length",
    "direct_loss_weight",
    "direct_head_hidden_dim",
    "loss_type",
    "quantiles",
    "quantile_huber_weight",
    "nll_huber_weight",
    "nll_min_sigma",
    "num_loop_steps",
    "loop_start_layer",
    "loop_end_layer",
    "loop_input_injection",
    "loop_use_router_embed",
)


def _apply_config_overrides(config: MIRAConfig, overrides: dict) -> MIRAConfig:
    bool_keys = {
        "time_aware_rotary",
        "use_input_time_features",
        "use_input_velocity_feature",
        "use_local_timescale",
        "use_time_conditioned_router",
        "learnable_ctrope_freq",
        "use_time_decay_bias",
        "use_additive_time_token",
        "use_target_dt_conditioning",
        "use_terminal_ode",
        "ode_adaptive_substeps",
        "ode_anchor_residual",
        "loop_input_injection",
        "loop_use_router_embed",
        "block_rollout_multiscale",
        "use_calendar_features",
        "use_calendar_ctx_attn",
    }
    int_keys = {
        "time_feature_dim",
        "time_feature_num_freqs",
        "local_timescale_window",
        "ode_hidden_dim",
        "ode_num_freqs",
        "ode_num_steps",
        "ode_traj_horizon",
        "ode_traj_substeps",
        "block_rollout_steps",
        "ode_harmonic_rank",
        "ode_context_query_dim",
        "ode_context_query_len",
        "ode_context_query_heads",
        "calendar_hidden_dim",
        "direct_horizon_length",
        "direct_head_hidden_dim",
        "num_loop_steps",
        "loop_start_layer",
        "loop_end_layer",
    }
    float_keys = {
        "time_scale",
        "time_snap_step",
        "time_velocity_clip",
        "ode_jump_loss_weight",
        "ode_traj_loss_weight",
        "ode_dt_compress_threshold",
        "block_rollout_weight",
        "ode_traj_slope_weight",
        "ode_traj_fft_weight",
        "direct_loss_weight",
        "quantile_huber_weight",
        "nll_huber_weight",
        "nll_min_sigma",
    }

    for key, val in overrides.items():
        if val is None:
            continue
        if key in bool_keys:
            setattr(config, key, bool(val))
        elif key in int_keys:
            setattr(config, key, int(val))
        elif key in float_keys:
            setattr(config, key, float(val))
        elif key == "time_snap":
            if isinstance(val, str) and val.lower() == "none":
                config.time_snap = None
            else:
                config.time_snap = val
        elif key == "quantiles":
            config.quantiles = [float(q) for q in val]
        elif key == "ode_func_hidden_dims":
            config.ode_func_hidden_dims = [int(d) for d in val]
        else:
            setattr(config, key, val)

    if getattr(config, "time_scale_method", "span") not in ("span", "median_dt"):
        raise ValueError(f"Unsupported time_scale_method: {config.time_scale_method}")
    if getattr(config, "time_snap", "decimal") not in (None, "decimal", "integer"):
        raise ValueError(f"Unsupported time_snap: {config.time_snap}")
    if float(getattr(config, "time_snap_step", 0.1)) <= 0.0:
        raise ValueError(f"time_snap_step must be positive, got {config.time_snap_step}")
    if getattr(config, "ode_func_type", "mlp") not in ("mlp", "gated_film", "hybrid_film"):
        raise ValueError(f"Unsupported ode_func_type: {config.ode_func_type}")
    if int(getattr(config, "ode_num_steps", 4)) < 1:
        raise ValueError(f"ode_num_steps must be >= 1, got {config.ode_num_steps}")
    if getattr(config, "loss_type", "huber") not in ("huber", "quantile", "gaussian_nll"):
        raise ValueError(f"Unsupported loss_type: {config.loss_type}")
    if getattr(config, "loss_type", "huber") == "quantile":
        qs = [float(q) for q in getattr(config, "quantiles", [])]
        if len(qs) < 2 or any(q <= 0.0 or q >= 1.0 for q in qs) or sorted(set(qs)) != qs:
            raise ValueError(f"Invalid quantiles: {qs}")
        if not any(abs(q - 0.5) < 1e-6 for q in qs):
            raise ValueError(f"quantiles must include 0.5 (median), got {qs}")
    if float(getattr(config, "nll_min_sigma", 1e-3)) <= 0.0:
        raise ValueError(f"nll_min_sigma must be positive, got {config.nll_min_sigma}")
    if int(getattr(config, "num_loop_steps", 1)) < 1:
        raise ValueError(f"num_loop_steps must be >= 1, got {config.num_loop_steps}")
    if hasattr(config, "get_loop_layer_range"):
        config.get_loop_layer_range()
    return config


class MIRARunner:
    def __init__(
            self,
            model_path: str = None,
            output_path: str = 'logs/mira',
            seed: int = 9899
    ):
        self.model_path = model_path
        self.output_path = output_path
        self.seed = seed

    def load_model(self, model_path: str = None, from_scratch: bool = False, **kwargs):
        if model_path is None:
            model_path = self.model_path

        if 'from_scatch' in kwargs:
            from_scratch = kwargs.pop('from_scatch') or from_scratch

        config_overrides = {
            k: kwargs.pop(k, None) for k in _MODEL_CONFIG_OVERRIDE_KEYS if k in kwargs
        }

        config = MIRAConfig.from_pretrained(model_path)
        _apply_config_overrides(config, config_overrides)

        requires_eager = bool(getattr(config, 'time_aware_rotary', True)) or bool(
            getattr(config, 'use_time_decay_bias', False)
        )

        attn = kwargs.pop('attn_implementation', None)
        if attn is None:
            attn = 'eager'
        elif attn == 'auto':
            if requires_eager:
                log_in_local_rank_0('CT-RoPE or continuous time-decay bias enabled; using Eager Attention.')
                attn = 'eager'
            else:
                try:
                    from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa
                    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa
                    attn = 'flash_attention_2'
                except Exception:
                    log_in_local_rank_0('Flash attention import failed, switching to eager attention.', type='warn')
                    attn = 'eager'

        if attn == 'flash_attention_2' and requires_eager:
            log_in_local_rank_0(
                'CT-RoPE / continuous time-decay bias is incompatible with flash_attention_2; switching to eager attention.',
                type='warn',
            )
            attn = 'eager'

        if attn == 'eager':
            log_in_local_rank_0('Use Eager Attention')
        elif attn == 'flash_attention_2':
            log_in_local_rank_0('Use Flash Attention 2')
        else:
            raise ValueError(f'Unknown attention method: {attn}')
        config._attn_implementation = attn
        kwargs['attn_implementation'] = attn

        if from_scratch:
            model = MIRAForPrediction(config)
        else:
            model = MIRAForPrediction(config)
            from MIRA.models.load_utils import load_pretrained_state_dict
            load_pretrained_state_dict(model, model_path)
        model.config.use_cache = False
        return model

    def train_model(self, from_scratch: bool = False, resume_from_checkpoint: str = None, **kwargs):
        setup_seed(self.seed)

        train_config = kwargs

        num_devices = get_world_size()
        
        global_batch_size = train_config.get('global_batch_size', None)
        micro_batch_size = train_config.get('micro_batch_size', None)

        if global_batch_size is None and micro_batch_size is None:
            raise ValueError('Must set at lease one argument: "global_batch_size" or "micro_batch_size"')
        elif global_batch_size is None:
            gradient_accumulation_steps = 1
            global_batch_size = micro_batch_size * num_devices
        elif micro_batch_size is None:
            micro_batch_size = math.ceil(global_batch_size / num_devices)
            gradient_accumulation_steps = 1
        else:
            if micro_batch_size * num_devices > global_batch_size:
                if num_devices > global_batch_size:
                    micro_batch_size = 1
                    global_batch_size = num_devices
                else:
                    micro_batch_size = math.ceil(global_batch_size / num_devices)
            gradient_accumulation_steps = math.ceil(global_batch_size / num_devices / micro_batch_size)
            global_batch_size = int(gradient_accumulation_steps * num_devices * micro_batch_size)

        if ('train_steps' in train_config
                and train_config['train_steps'] is not None
                and train_config['train_steps'] > 0):
            train_steps = int(train_config["train_steps"])
            num_train_epochs = -1
        else:
            train_steps = -1
            num_train_epochs = _safe_float(train_config.get("num_train_epochs", 1))

        precision = train_config.get('precision', 'bf16')
        if precision not in ['bf16', 'fp16', 'fp32']:
            log_in_local_rank_0(f'Precision {precision} is not set, use fp32 default!', type='warn')
            precision = 'fp32'

        if precision == 'bf16':
            torch_dtype = torch.bfloat16
        elif precision == 'fp16':
            torch_dtype = torch.float32
        elif precision == 'fp32':
            torch_dtype = torch.float32
        else:
            raise ValueError(f'Unsupported precision {precision}')
        
        '''
        #### Our original code ####
        '''

        is_time_aware_dataset = train_config.get('time_aware_dataset', True)
        data_path = train_config['data_path']
        max_length = train_config['max_length']

        current_data_collator = None

        if is_time_aware_dataset and data_path.endswith('.jsonl'):
            time_normalization = train_config.get(
                'time_normalization_method',
                train_config.get('time_normalization', None),
            )
            quantize_res = train_config.get('time_quantize_resolution', None)
            auto_quantize = train_config.get('time_auto_quantize', False)
            sample_size = train_config.get('data_sample_size', 1000)

            base_dataset = TimeAwareJSONLDataset(
                data_path=data_path,
                time_normalization=time_normalization,
                quantize_resolution=quantize_res,
                auto_quantize=auto_quantize,
                sample_size=sample_size,
                data_normalizer=None,
            )

            window_dataset = TimeAwareWindowDataset(
                dataset=base_dataset,
                context_length=max_length,
                prediction_length=0,
                min_valid_history=train_config.get('min_valid_history', 1),
                normalization_method=train_config.get('normalization_method'),
                dense_ode_supervision=train_config.get('dense_ode_supervision', False),
                ode_num_jump_targets=train_config.get('ode_num_jump_targets', 0),
                ode_max_jump_steps=train_config.get('ode_max_jump_steps', 8),
                ode_traj_anchors=train_config.get('ode_traj_anchors', 0),
                ode_traj_horizon=train_config.get('ode_traj_horizon', 0),
                aug_drop_prob=train_config.get('aug_drop_prob', 0.0),
                aug_drop_prob_max=train_config.get('aug_drop_prob_max', 0.0),
                aug_block_mask_prob=train_config.get('aug_block_mask_prob', 0.0),
                aug_block_max_ratio=train_config.get('aug_block_max_ratio', 0.25),
                aug_time_scale_jitter=train_config.get('aug_time_scale_jitter', 0.0),
                aug_multilen_crop_prob=train_config.get('aug_multilen_crop_prob', 0.0),
                aug_traj_skip_prob=train_config.get('aug_traj_skip_prob', 0.0),
                causal_traj_norm=train_config.get('causal_traj_norm', False),
                use_calendar_features=bool(train_config.get('use_calendar_features', False)),
                calendar_dropout_prob=float(train_config.get('calendar_dropout_prob', 0.0)),
                allow_short_sequences=train_config.get('allow_short_sequences', False),
                window_stride=train_config.get('window_stride', 1) or 1,
                direct_horizon_length=int(train_config.get('direct_horizon_length') or 0),
            )
            train_ds = window_dataset
            current_data_collator = time_aware_collate_fn

        else:
            log_in_local_rank_0('Loading non-time-aware dataset...')
            dataset = MIRADataset(
                data_path,
                normalization_method=train_config["normalization_method"]
            )
            log_in_local_rank_0('Processing dataset to fixed-size sub-sequences...')

            window_dataset = MIRAWindowDataset(
                dataset,
                context_length=max_length,
                prediction_length=0,
                shuffle=False
            )
            train_ds = window_dataset
        
        '''
        Code from time_moe.models.runner
        https://github.com/Time-MoE/Time-MoE
        '''

        log_in_local_rank_0(f'Set global_batch_size to {global_batch_size}')
        log_in_local_rank_0(f'Set micro_batch_size to {micro_batch_size}')
        log_in_local_rank_0(f'Set gradient_accumulation_steps to {gradient_accumulation_steps}')
        log_in_local_rank_0(f'Set precision to {precision}')
        log_in_local_rank_0(f'Set normalization to {train_config["normalization_method"]}')

        training_args = MIRATrainingArguments(
            output_dir=self.output_path,
            num_train_epochs=num_train_epochs,
            max_steps=train_steps,
            evaluation_strategy=train_config.get("evaluation_strategy", 'no'),
            eval_steps=_safe_float(train_config.get("eval_steps", None)),
            save_strategy=train_config.get("save_strategy", "no"),
            save_steps=_safe_float(train_config.get("save_steps", None)),
            learning_rate=float(train_config.get("learning_rate", 1e-5)),
            min_learning_rate=float(train_config.get("min_learning_rate", 0)),
            new_module_lr_multiplier=float(train_config.get("new_module_lr_multiplier", 1.0)),
            calendar_lr_multiplier=float(train_config.get("calendar_lr_multiplier", 1.0)),
            freeze_backbone=bool(train_config.get("freeze_backbone", False)),
            adam_beta1=float(train_config.get("adam_beta1", 0.9)),
            adam_beta2=float(train_config.get("adam_beta2", 0.95)),
            adam_epsilon=float(train_config.get("adam_epsilon", 1e-8)),
            lr_scheduler_type=train_config.get("lr_scheduler_type", 'constant'),
            warmup_ratio=float(train_config.get("warmup_ratio") or 0.0),
            warmup_steps=int(train_config.get("warmup_steps", 0)),
            weight_decay=float(train_config.get("weight_decay", 0.1)),
            per_device_train_batch_size=int(micro_batch_size),
            per_device_eval_batch_size=int(micro_batch_size * 2),
            gradient_accumulation_steps=int(gradient_accumulation_steps),
            gradient_checkpointing=train_config.get("gradient_checkpointing", False),
            gradient_checkpointing_kwargs={"use_reentrant": False} if train_config.get("gradient_checkpointing", False) else None,
            bf16=True if precision == 'bf16' else False,
            fp16=True if precision == 'fp16' else False,
            deepspeed=train_config.get("deepspeed"),
            push_to_hub=False,
            logging_first_step=True,
            log_on_each_node=False,
            logging_steps=int(train_config.get('logging_steps', 1)),
            seed=self.seed,
            data_seed=self.seed,
            max_grad_norm=train_config.get('max_grad_norm', 1.0),
            optim=train_config.get('optim', 'adamw_torch'),
            torch_compile=train_config.get('torch_compile', False),
            dataloader_num_workers=train_config.get('dataloader_num_workers') or 2,
            ddp_find_unused_parameters=(num_devices > 1),

            logging_dir=os.path.join(self.output_path, 'tb_logs'),
            save_only_model=train_config.get('save_only_model', True),
            save_total_limit=train_config.get('save_total_limit'),
        )

        model_path = train_config.pop('model_path', None) or self.model_path
        if model_path is not None:
            load_overrides = {
                k: train_config.get(k, None)
                for k in _MODEL_CONFIG_OVERRIDE_KEYS
                if train_config.get(k, None) is not None
            }
            model = self.load_model(
                model_path=model_path,
                from_scratch=from_scratch,
                torch_dtype=torch_dtype,
                attn_implementation=train_config.get('attn_implementation', 'eager'),
                **load_overrides,
            )
            log_in_local_rank_0(f'Load model parameters from: {model_path}')
        else:
            raise ValueError('Model path is None')

        if train_config.get('train_direct_head_only', False):
            num_direct = 0
            for name, param in model.named_parameters():
                param.requires_grad = "direct_head" in name
                if param.requires_grad:
                    num_direct += param.numel()
            if num_direct == 0:
                raise ValueError("train_direct_head_only=True requires direct_horizon_length > 0.")
            log_in_local_rank_0(f'Training the direct multi-horizon head only: {length_to_str(num_direct)} parameters')
        elif training_args.freeze_backbone:
            num_trainable_frozen_mode = 0
            for name, param in model.named_parameters():
                if model.is_new_module_param(name):
                    param.requires_grad = True
                    num_trainable_frozen_mode += param.numel()
                else:
                    param.requires_grad = False
            if num_trainable_frozen_mode == 0:
                raise ValueError(
                    "freeze_backbone=True left 0 trainable parameters. Enable at least one new time/ODE/probabilistic/loop module."
                )
            if training_args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            log_in_local_rank_0(
                f'Froze pretrained backbone; trainable new-module parameters: {length_to_str(num_trainable_frozen_mode)}'
            )

        num_total_params = 0
        num_trainable_params = 0
        for p in model.parameters():
            n_el = reduce(mul, p.shape)
            num_total_params += n_el
            if p.requires_grad:
                num_trainable_params += n_el

        log_in_local_rank_0(train_config)
        log_in_local_rank_0(training_args)
        log_in_local_rank_0(model.config)
        log_in_local_rank_0(
            f'Number of the model parameters: {length_to_str(num_total_params)} '
            f'(trainable: {length_to_str(num_trainable_params)})'
        )

        if train_steps > 0:
            total_train_tokens = train_steps * global_batch_size * train_config['max_length']
            log_in_local_rank_0(f'Tokens will consume: {length_to_str(total_train_tokens)}')

        if train_ds is None:
            raise RuntimeError("train_ds was not properly initialized. Check dataset loading logic.")
        trainer = MIRATrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            data_collator=current_data_collator,
        )
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        trainer.save_model(self.output_path)
        log_in_local_rank_0(f'Saving model to {self.output_path}')

        return trainer.model

def setup_seed(seed: int = 9899):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def length_to_str(length):
    if length >= 1e12:
        return f'{length / 1e12:.3f}T'
    if length >= 1e9:
        return f'{length / 1e9:.3f}B'
    elif length >= 1e6:
        return f'{length / 1e6:.3f}M'
    else:
        return f'{length / 1e3:.3f}K'


def _safe_float(number):
    if number is None:
        return None
    else:
        return float(number)
