#!/usr/bin/env python
# -*- coding:utf-8 _*-


import math
from dataclasses import field, dataclass
from functools import partial

import inspect

import transformers
import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import get_scheduler


class MIRATrainer(transformers.Trainer):
    epsilon = 1e-8

    def __init__(self, label_column: str = 'labels', loss_mask_column: str = 'loss_masks', *positional_args, **kwargs):
        super().__init__(*positional_args, **kwargs)
        self.tokenizer = kwargs.get("tokenizer", None)
        self.label_column = label_column
        self.loss_mask_column = loss_mask_column
        self._tb_metric_sums = {}
        self._tb_metric_counts = {}

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        base_model = getattr(model, "module", model)
        metrics = getattr(base_model, "_last_loss_metrics", None)
        if model.training and isinstance(metrics, dict):
            for k, v in metrics.items():
                if isinstance(v, torch.Tensor):
                    vd = v.detach().float()
                    if k in self._tb_metric_sums:
                        self._tb_metric_sums[k] = self._tb_metric_sums[k] + vd
                        self._tb_metric_counts[k] += 1
                    else:
                        self._tb_metric_sums[k] = vd
                        self._tb_metric_counts[k] = 1
        return (loss, outputs) if return_outputs else loss

    def _collect_tb_diagnostics(self):
        diag = {}
        for k, s in list(self._tb_metric_sums.items()):
            cnt = max(1, int(self._tb_metric_counts.get(k, 1)))
            val = float((s / cnt).item())
            if math.isfinite(val):
                diag[k] = round(val, 6)
        self._tb_metric_sums.clear()
        self._tb_metric_counts.clear()

        if self.optimizer is not None and self.optimizer.param_groups:
            lrs = [float(pg.get("lr", 0.0)) for pg in self.optimizer.param_groups]
            if lrs:
                diag["lr_backbone"] = min(lrs)
                diag["lr_new"] = max(lrs)
                for pg in self.optimizer.param_groups:
                    gname = pg.get("group_name")
                    if gname == "backbone":
                        diag["lr_backbone"] = float(pg.get("lr", 0.0))
                    elif gname == "new":
                        diag["lr_new"] = float(pg.get("lr", 0.0))
                    elif gname == "calendar":
                        diag["lr_cal"] = float(pg.get("lr", 0.0))

        base_model = getattr(self.model, "module", self.model)
        inner = getattr(base_model, "model", None)
        if inner is not None:
            lc = getattr(inner, "loop_controller", None)
            if lc is not None and getattr(lc, "loop_out_gate", None) is not None:
                diag["gate_loop_abs"] = round(float(lc.loop_out_gate.detach().float().abs().mean().item()), 6)
            emb = getattr(inner, "embed_layer", None)
            if emb is not None and getattr(emb, "time_add_proj", None) is not None:
                diag["time_add_abs"] = round(float(emb.time_add_proj.weight.detach().float().abs().mean().item()), 6)
            layers = getattr(inner, "layers", None)
            if layers is not None:
                freq_vals = []
                for layer in layers:
                    attn = getattr(layer, "self_attn", None)
                    re = getattr(attn, "rotary_emb", None) if attn is not None else None
                    lfs = getattr(re, "log_freq_scale", None) if re is not None else None
                    if lfs is not None:
                        freq_vals.append(float(torch.exp(lfs.detach().float().clamp(-4.0, 4.0)).mean().item()))
                if freq_vals:
                    diag["ctrope_freq_mean"] = round(sum(freq_vals) / len(freq_vals), 6)

        ode_blk = getattr(base_model, "ode_extrapolation_block", None)
        ode_fn = getattr(ode_blk, "ode_func", None) if ode_blk is not None else None
        if ode_fn is not None:
            res_ode = getattr(ode_fn, "residual_ode", None)
            if res_ode is not None and getattr(res_ode, "out_proj", None) is not None:
                diag["ode_res_abs"] = round(float(res_ode.out_proj.weight.detach().float().abs().mean().item()), 6)
            elif getattr(ode_fn, "out_proj", None) is not None:
                diag["ode_out_abs"] = round(float(ode_fn.out_proj.weight.detach().float().abs().mean().item()), 6)
            net = getattr(ode_fn, "net", None)
            if net is not None and len(net) > 0 and hasattr(net[-1], "weight"):
                diag["ode_net_abs"] = round(float(net[-1].weight.detach().float().abs().mean().item()), 6)

        if ode_blk is not None:
            harm = getattr(ode_blk, "harmonic_ode", None)
            if harm is not None:
                diag["ode_harm_rot_abs"] = round(float(harm.rot_gate.detach().float().abs().mean().item()), 6)
                diag["ode_harm_phase_abs"] = round(float(harm.phase_proj.weight.detach().float().abs().mean().item()), 6)
            ctrl = getattr(ode_blk, "context_controller", None)
            if ctrl is not None:
                diag["ode_ctrl_drive_abs"] = round(float(ctrl.drive_out.weight.detach().float().abs().mean().item()), 6)
                diag["ode_ctrl_read_abs"] = round(float(ctrl.readout_out.weight.detach().float().abs().mean().item()), 6)
                if getattr(ctrl, "cal_drive_out", None) is not None:
                    diag["cal_ode_drive_abs"] = round(float(ctrl.cal_drive_out.weight.detach().float().abs().mean().item()), 6)
                if getattr(ctrl, "cal_read_out", None) is not None:
                    diag["cal_ode_read_abs"] = round(float(ctrl.cal_read_out.weight.detach().float().abs().mean().item()), 6)
                if getattr(ctrl, "cal_phase_weight", None) is not None:
                    diag["cal_attn_abs"] = round(float(ctrl.cal_phase_weight.detach().float().abs().mean().item()), 6)

        if inner is not None and getattr(inner, "calendar_input_out", None) is not None:
            diag["cal_in_abs"] = round(float(inner.calendar_input_out.weight.detach().float().abs().mean().item()), 6)

        dh = getattr(base_model, "direct_head", None)
        if dh is not None and getattr(dh, "out_layer", None) is not None:
            diag["direct_head_abs"] = round(float(dh.out_layer.weight.detach().float().abs().mean().item()), 6)
        return diag

    def log(self, logs: dict, *args, **kwargs):
        if isinstance(logs, dict) and "loss" in logs and self._tb_metric_sums is not None:
            logs = dict(logs)
            logs.update(self._collect_tb_diagnostics())
        return super().log(logs, *args, **kwargs)

    # Separate optimizer LR groups for pretrained backbone, time/ODE modules, and optional calendar params.
    def create_optimizer(self):
        mult = float(getattr(self.args, "new_module_lr_multiplier", 1.0))
        cal_mult = float(getattr(self.args, "calendar_lr_multiplier", 1.0))
        if mult <= 0.0:
            raise ValueError(f"new_module_lr_multiplier must be positive, got {mult}")
        if cal_mult <= 0.0:
            raise ValueError(f"calendar_lr_multiplier must be positive, got {cal_mult}")
        if abs(mult - 1.0) < 1e-12 and abs(cal_mult - 1.0) < 1e-12:
            return super().create_optimizer()

        if self.optimizer is None:
            opt_model = self.model
            if hasattr(self, "get_decay_parameter_names"):
                decay_parameters = set(self.get_decay_parameter_names(opt_model))
            else:
                decay_parameters = {
                    name
                    for name, _ in opt_model.named_parameters()
                    if "bias" not in name and "norm" not in name.lower()
                }

            from MIRA.models.modeling_mira import MIRAForPrediction
            is_new_fn = getattr(opt_model, "is_new_module_param", None)
            if is_new_fn is None and hasattr(opt_model, "module"):
                is_new_fn = getattr(opt_model.module, "is_new_module_param", None)
            if is_new_fn is None:
                is_new_fn = MIRAForPrediction.is_new_module_param

            is_cal_fn = getattr(opt_model, "is_calendar_module_param", None)
            if is_cal_fn is None and hasattr(opt_model, "module"):
                is_cal_fn = getattr(opt_model.module, "is_calendar_module_param", None)
            if is_cal_fn is None:
                is_cal_fn = MIRAForPrediction.is_calendar_module_param

            base_lr = float(self.args.learning_rate)
            new_lr = base_lr * mult
            cal_lr = base_lr * cal_mult
            wd = float(self.args.weight_decay)

            pretrained_decay = []
            pretrained_no_decay = []
            new_decay = []
            new_no_decay = []
            cal_decay = []
            cal_no_decay = []

            for name, param in opt_model.named_parameters():
                if not param.requires_grad:
                    continue
                in_decay = name in decay_parameters
                if abs(cal_mult - 1.0) >= 1e-12 and bool(is_cal_fn(name)):
                    if in_decay:
                        cal_decay.append(param)
                    else:
                        cal_no_decay.append(param)
                elif abs(mult - 1.0) >= 1e-12 and bool(is_new_fn(name)):
                    if in_decay:
                        new_decay.append(param)
                    else:
                        new_no_decay.append(param)
                else:
                    if in_decay:
                        pretrained_decay.append(param)
                    else:
                        pretrained_no_decay.append(param)

            optimizer_grouped_parameters = []
            if pretrained_decay:
                optimizer_grouped_parameters.append(
                    {"params": pretrained_decay, "weight_decay": wd, "lr": base_lr, "group_name": "backbone"}
                )
            if pretrained_no_decay:
                optimizer_grouped_parameters.append(
                    {"params": pretrained_no_decay, "weight_decay": 0.0, "lr": base_lr, "group_name": "backbone"}
                )
            if new_decay:
                optimizer_grouped_parameters.append(
                    {"params": new_decay, "weight_decay": wd, "lr": new_lr, "group_name": "new"}
                )
            if new_no_decay:
                optimizer_grouped_parameters.append(
                    {"params": new_no_decay, "weight_decay": 0.0, "lr": new_lr, "group_name": "new"}
                )
            if cal_decay:
                optimizer_grouped_parameters.append(
                    {"params": cal_decay, "weight_decay": wd, "lr": cal_lr, "group_name": "calendar"}
                )
            if cal_no_decay:
                optimizer_grouped_parameters.append(
                    {"params": cal_no_decay, "weight_decay": 0.0, "lr": cal_lr, "group_name": "calendar"}
                )
            print(
                f"[optimizer] backbone={len(pretrained_decay)+len(pretrained_no_decay)} (lr={base_lr:.2e}), "
                f"new={len(new_decay)+len(new_no_decay)} (lr={new_lr:.2e}), "
                f"calendar={len(cal_decay)+len(cal_no_decay)} (lr={cal_lr:.2e})",
                flush=True,
            )

            if not optimizer_grouped_parameters:
                raise ValueError("No trainable parameters found when creating optimizer.")

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        optimizer = self.optimizer if optimizer is None else optimizer
        min_lr_ratio = (
            self.args.min_learning_rate / self.args.learning_rate
            if self.args.learning_rate > 0
            else 0.0
        )
        if self.lr_scheduler is None:
            if self.args.lr_scheduler_type == 'cosine':
                self.lr_scheduler = get_cosine_schedule_with_warmup_min_lr(
                    optimizer=optimizer,
                    num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                    num_training_steps=num_training_steps,
                    min_lr_ratio=min_lr_ratio,
                )
            else:
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=optimizer,
                    num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                    num_training_steps=num_training_steps,
                )
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            signature = inspect.signature(self.model.forward)
            params = list(signature.parameters.keys())
            self._signature_columns = list(set(
                params + self.label_names + [
                    "label",
                    "label_ids",
                    self.label_column,
                    self.loss_mask_column
                ]
            ))


@dataclass
class MIRATrainingArguments(transformers.TrainingArguments):
    min_learning_rate: float = field(
        default=0, metadata={"help": "Minimum learning rate for cosine_schedule"}
    )
    new_module_lr_multiplier: float = field(
        default=1.0,
        metadata={
            "help": "Learning rate multiplier for newly introduced time/ODE/probabilistic modules relative to pretrained backbone."
        },
    )
    calendar_lr_multiplier: float = field(
        default=1.0,
        metadata={
            "help": "Dedicated LR multiplier ONLY for the newly added optional calendar side-channel parameters."
        },
    )
    freeze_backbone: bool = field(
        default=False,
        metadata={
            "help": "Freeze pretrained backbone weights and train only newly introduced time/ODE/probabilistic modules."
        },
    )


def _get_cosine_schedule_with_warmup_and_min_lr_lambda(
        current_step: int, *, num_warmup_steps: int, num_training_steps: int, num_cycles: float, min_lr_ratio: float,
):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    cosine_ratio = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))

    return max(min_lr_ratio, min_lr_ratio + (1 - min_lr_ratio) * cosine_ratio)


def get_cosine_schedule_with_warmup_min_lr(
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        num_cycles: float = 0.5,
        min_lr_ratio: float = 0,
        last_epoch: int = -1
):
    lr_lambda = partial(
        _get_cosine_schedule_with_warmup_and_min_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
        min_lr_ratio=min_lr_ratio,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)
