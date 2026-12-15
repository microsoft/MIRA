# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Optional

import torch
import torch.nn.functional as F

import numpy as np
from .utils_time_normalization import (
    compute_time_norm_stats,
    parse_time_input_to_unix_and_rel,
    compute_calendar_features_np,
)


def compute_context_value_stats(context_values: torch.Tensor, eps: float = 1e-6):
    mean = context_values.mean(dim=1, keepdim=True)
    std = context_values.std(dim=1, keepdim=True, unbiased=False)
    std = torch.where(std < eps, torch.ones_like(std), std)
    return mean, std


def normalize(values, mean, std):
    return (values - mean) / std


def denormalize(values, mean, std):
    return values * std + mean


def _to_stat_tensor(stat, ref: torch.Tensor) -> torch.Tensor:
    if not isinstance(stat, torch.Tensor):
        return torch.tensor(stat, device=ref.device, dtype=ref.dtype).view(1, 1)
    stat = stat.to(device=ref.device, dtype=ref.dtype)
    if stat.dim() == 0:
        stat = stat.view(1, 1)
    elif stat.dim() == 1:
        stat = stat.unsqueeze(1)
    return stat


# Strictly causal autoregressive / Block-ODE forecasting with KV-cache and optional calendar timestamps.
def mira_predict_autoregressive_norm(
    model,
    values: torch.Tensor,
    times: Optional[torch.Tensor] = None,
    context_len: int = 512,
    pred_len: int = 96,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    use_cache: bool = True,
    use_ode: bool = True,
    num_loop_steps: Optional[int] = None,
    ode_block_size: int = 1,
    start_ts=None,
    raw_timestamps=None,
    calendar_features: Optional[torch.Tensor] = None,
):
    ref_param = next(model.parameters())
    device = ref_param.device
    model_dtype = ref_param.dtype

    squeeze_batch = values.dim() == 1
    if values.dim() == 1:
        values = values.unsqueeze(0)
    if times is None and raw_timestamps is None:
        total_t = max(int(values.shape[1]), int(context_len) + int(pred_len))
        times = torch.arange(total_t, dtype=torch.float32).unsqueeze(0).expand(values.shape[0], -1).clone()
    elif times is not None and times.dim() == 1:
        times = times.unsqueeze(0)

    all_cal_t = None
    if calendar_features is not None:
        all_cal_t = calendar_features.to(device=device, dtype=torch.float32)
        if all_cal_t.dim() == 2:
            all_cal_t = all_cal_t.unsqueeze(0)
    elif raw_timestamps is not None or start_ts is not None:
        B_cur = int(values.shape[0])
        if raw_timestamps is not None:
            if isinstance(raw_timestamps, (list, tuple)) and len(raw_timestamps) > 0 and isinstance(raw_timestamps[0], (list, tuple, np.ndarray)):
                rows_raw = raw_timestamps
            else:
                rows_raw = [raw_timestamps] * B_cur
            rel_rows, cal_rows = [], []
            for bi in range(B_cur):
                rel_np, unix_np = parse_time_input_to_unix_and_rel(rows_raw[bi])
                rel_rows.append(rel_np)
                if unix_np is not None:
                    diffs = np.diff(unix_np[:context_len])
                    pos = diffs[diffs > 0]
                    dt_s = float(np.median(pos)) if pos.size > 0 else 1.0
                    cal_rows.append(compute_calendar_features_np(unix_np, dt_sec=dt_s, has_calendar=True))
                else:
                    cal_rows.append(compute_calendar_features_np(None, has_calendar=False, shape=(len(rel_np),)))
            times = torch.from_numpy(np.stack(rel_rows, axis=0).astype(np.float32))
            all_cal_t = torch.from_numpy(np.stack(cal_rows, axis=0)).to(device=device, dtype=torch.float32)
        else:
            t_np = times.detach().cpu().numpy().astype(np.float64)
            if isinstance(start_ts, (list, tuple, np.ndarray, torch.Tensor)):
                st_list = start_ts.detach().cpu().tolist() if isinstance(start_ts, torch.Tensor) else list(start_ts)
                if len(st_list) == 1 and B_cur > 1:
                    st_list = st_list * B_cur
            else:
                st_list = [start_ts] * B_cur
            cal_rows = []
            for bi in range(B_cur):
                _, unix_np = parse_time_input_to_unix_and_rel(t_np[bi], start_ts=st_list[bi])
                if unix_np is not None:
                    diffs = np.diff(unix_np[:context_len])
                    pos = diffs[diffs > 0]
                    dt_s = float(np.median(pos)) if pos.size > 0 else 1.0
                    cal_rows.append(compute_calendar_features_np(unix_np, dt_sec=dt_s, has_calendar=True))
                else:
                    cal_rows.append(compute_calendar_features_np(None, has_calendar=False, shape=(t_np.shape[1],)))
            all_cal_t = torch.from_numpy(np.stack(cal_rows, axis=0)).to(device=device, dtype=torch.float32)

    values = values.to(device=device, dtype=torch.float32)
    times = times.to(device=device, dtype=torch.float32)

    if times.shape[1] < context_len + pred_len:
        raise ValueError(
            f"times length ({times.shape[1]}) must be >= context_len + pred_len ({context_len + pred_len})."
        )

    hist_vals_raw = values[:, :context_len]
    hist_times = times[:, :context_len]
    fut_times = times[:, context_len : context_len + pred_len]

    if mean is None or std is None:
        ctx_mean, ctx_std = compute_context_value_stats(hist_vals_raw)
        mean_t = ctx_mean if mean is None else _to_stat_tensor(mean, hist_vals_raw)
        std_t = ctx_std if std is None else _to_stat_tensor(std, hist_vals_raw)
    else:
        mean_t = _to_stat_tensor(mean, hist_vals_raw)
        std_t = _to_stat_tensor(std, hist_vals_raw)

    hist_vals = normalize(hist_vals_raw, mean_t, std_t)

    model_config = getattr(model, "config", None)
    time_scale_method = getattr(model_config, "time_scale_method", "span")
    time_norm_stats = compute_time_norm_stats(hist_times, scale_method=time_scale_method)

    preds_norm = []
    past_key_values = None
    past_ode_ctx_hidden = None
    past_ode_ctx_times = None
    past_ode_ctx_cal = None
    cur_vals = hist_vals.clone()
    cur_times = hist_times.clone()
    cur_cal = all_cal_t[:, :context_len, :].clone() if all_cal_t is not None else None
    fut_cal = all_cal_t[:, context_len : context_len + pred_len, :] if all_cal_t is not None else None

    def _as_3d(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1) if x.dim() == 2 else x

    extra_model_kwargs = {}
    if num_loop_steps is not None:
        extra_model_kwargs["num_loop_steps"] = int(num_loop_steps)

    block_size = max(1, int(ode_block_size))
    done = 0
    prev_chunk_len = 0
    while done < pred_len:
        k = min(block_size, pred_len - done) if use_ode else 1
        if block_size > 1 and use_ode:
            target_kw = {"future_time_values": fut_times[:, done : done + k]}
            if fut_cal is not None:
                target_kw["future_calendar_features"] = fut_cal[:, done : done + k, :]
        else:
            target_kw = {"next_target_time_values": fut_times[:, done : done + 1] if use_ode else None}

        if use_cache:
            if done == 0:
                inp_vals = _as_3d(cur_vals).to(dtype=model_dtype)
                inp_times = cur_times
                inp_cal = cur_cal
                past_t = None
                prev_inp = None
            else:
                inp_vals = _as_3d(cur_vals[:, -prev_chunk_len:]).to(dtype=model_dtype)
                inp_times = cur_times[:, -prev_chunk_len:]
                inp_cal = cur_cal[:, -prev_chunk_len:, :] if cur_cal is not None else None
                past_t = cur_times[:, :-prev_chunk_len]
                prev_inp = _as_3d(cur_vals[:, -prev_chunk_len - 1 : -prev_chunk_len]).to(dtype=model_dtype)

            with torch.no_grad():
                out = model(
                    input_ids=inp_vals,
                    time_values=inp_times,
                    past_key_values=past_key_values,
                    use_cache=True,
                    time_norm_stats=time_norm_stats,
                    normalize_time=True,
                    past_time_values=past_t,
                    prev_input_ids=prev_inp,
                    past_ode_ctx_hidden=past_ode_ctx_hidden,
                    past_ode_ctx_times=past_ode_ctx_times,
                    past_ode_ctx_cal=past_ode_ctx_cal,
                    calendar_features=inp_cal,
                    return_dict=True,
                    **target_kw,
                    **extra_model_kwargs,
                )
            past_key_values = out.past_key_values
            past_ode_ctx_hidden = getattr(out, "ode_ctx_hidden", None)
            past_ode_ctx_times = getattr(out, "ode_ctx_times", None)
            past_ode_ctx_cal = getattr(out, "ode_ctx_cal", None)
        else:
            inp_vals = _as_3d(cur_vals).to(dtype=model_dtype)
            inp_times = cur_times
            with torch.no_grad():
                out = model(
                    input_ids=inp_vals,
                    time_values=inp_times,
                    use_cache=False,
                    time_norm_stats=time_norm_stats,
                    normalize_time=True,
                    calendar_features=cur_cal,
                    return_dict=True,
                    **target_kw,
                    **extra_model_kwargs,
                )

        if block_size > 1 and use_ode:
            chunk_norm = out.logits[:, -k:, :].to(torch.float32)
            preds_norm.append(chunk_norm)
            append_vals = chunk_norm.squeeze(-1) if cur_vals.dim() == 2 else chunk_norm
        else:
            next_norm = out.logits[:, -1, :].to(torch.float32)
            preds_norm.append(next_norm.unsqueeze(1))
            append_vals = next_norm if cur_vals.dim() == 2 else next_norm.unsqueeze(1)

        cur_vals = torch.cat([cur_vals, append_vals], dim=1)
        cur_times = torch.cat([cur_times, fut_times[:, done : done + k]], dim=1)
        if cur_cal is not None and fut_cal is not None:
            cur_cal = torch.cat([cur_cal, fut_cal[:, done : done + k, :]], dim=1)
        prev_chunk_len = k
        done += k

    preds_norm_tensor = torch.cat(preds_norm, dim=1)
    if preds_norm_tensor.shape[-1] == 1:
        preds_norm_tensor = preds_norm_tensor.squeeze(-1)

    preds = denormalize(preds_norm_tensor, mean_t, std_t)

    if squeeze_batch or preds.shape[0] == 1:
        return preds.squeeze(0)
    return preds


def mira_predict_direct_norm(
    model,
    values: torch.Tensor,
    times: torch.Tensor,
    context_len: int,
    pred_len: int,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    num_loop_steps: Optional[int] = None,
):
    model_config = getattr(model, "config", None)
    horizon = int(getattr(model_config, "direct_horizon_length", 0))
    if horizon <= 0 or getattr(model, "direct_head", None) is None:
        raise ValueError("Model has no direct multi-horizon head (config.direct_horizon_length == 0).")
    if int(getattr(model_config, "input_size", 1)) != 1:
        raise NotImplementedError("mira_predict_direct_norm supports input_size == 1 only.")

    ref_param = next(model.parameters())
    device = ref_param.device
    model_dtype = ref_param.dtype
    squeeze_batch = values.dim() == 1
    if values.dim() == 1:
        values = values.unsqueeze(0)
    if times.dim() == 1:
        times = times.unsqueeze(0)
    values = values.to(device=device, dtype=torch.float32)
    times = times.to(device=device, dtype=torch.float32)
    if times.shape[1] < context_len + pred_len:
        raise ValueError(
            f"times length ({times.shape[1]}) must be >= context_len + pred_len ({context_len + pred_len})."
        )

    hist_vals_raw = values[:, :context_len]
    hist_times = times[:, :context_len]
    fut_times = times[:, context_len : context_len + pred_len]

    if mean is None or std is None:
        ctx_mean, ctx_std = compute_context_value_stats(hist_vals_raw)
        mean_t = ctx_mean if mean is None else _to_stat_tensor(mean, hist_vals_raw)
        std_t = ctx_std if std is None else _to_stat_tensor(std, hist_vals_raw)
    else:
        mean_t = _to_stat_tensor(mean, hist_vals_raw)
        std_t = _to_stat_tensor(std, hist_vals_raw)
    cur_vals = normalize(hist_vals_raw, mean_t, std_t)
    cur_times = hist_times.clone()

    time_scale_method = getattr(model_config, "time_scale_method", "span")
    time_norm_stats = compute_time_norm_stats(hist_times, scale_method=time_scale_method)
    extra_model_kwargs = {}
    if num_loop_steps is not None:
        extra_model_kwargs["num_loop_steps"] = int(num_loop_steps)

    preds_norm = []
    done = 0
    while done < pred_len:
        n = min(horizon, pred_len - done)
        with torch.no_grad():
            out = model(
                input_ids=cur_vals.unsqueeze(-1).to(dtype=model_dtype),
                time_values=cur_times,
                use_cache=False,
                time_norm_stats=time_norm_stats,
                normalize_time=True,
                return_dict=True,
                **extra_model_kwargs,
            )
        chunk = out.direct_predictions.to(torch.float32)[:, :n]
        preds_norm.append(chunk)
        cur_vals = torch.cat([cur_vals, chunk], dim=1)
        cur_times = torch.cat([cur_times, fut_times[:, done : done + n]], dim=1)
        done += n

    preds = denormalize(torch.cat(preds_norm, dim=1), mean_t, std_t)
    if squeeze_batch or preds.shape[0] == 1:
        return preds.squeeze(0)
    return preds


def mira_evaluate_one_window_norm(
    model,
    values: torch.Tensor,
    times: torch.Tensor,
    context_len: int = 12,
    pred_len: int = 6,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    use_cache: bool = True,
    use_ode: bool = True,
    num_loop_steps: Optional[int] = None,
    ode_block_size: int = 1,
):
    device = next(model.parameters()).device
    if values.dim() == 1:
        values = values.unsqueeze(0)
    if times.dim() == 1:
        times = times.unsqueeze(0)

    values = values.to(device=device, dtype=torch.float32)
    times = times.to(device=device, dtype=torch.float32)

    gt = values[:, context_len : context_len + pred_len].squeeze(0)

    preds = mira_predict_autoregressive_norm(
        model,
        values,
        times,
        context_len,
        pred_len,
        mean=mean,
        std=std,
        use_cache=use_cache,
        use_ode=use_ode,
        num_loop_steps=num_loop_steps,
        ode_block_size=ode_block_size,
    )

    rmse = torch.sqrt(F.mse_loss(preds, gt))
    mae = F.l1_loss(preds, gt)

    return preds, gt, rmse.item(), mae.item()