# Copyright (c) Microsoft
# Licensed under MIT

from typing import Optional, Tuple
import torch


def safe_nanmin(x: torch.Tensor, dim=1, keepdim=True):
    mask = torch.isnan(x)
    if mask.any():
        x = x.clone()
        x[mask] = torch.inf
    values, _ = torch.min(x, dim=dim, keepdim=keepdim)
    return values


def safe_nanmax(x: torch.Tensor, dim=1, keepdim=True):
    mask = torch.isnan(x)
    if mask.any():
        x = x.clone()
        x[mask] = -torch.inf
    values, _ = torch.max(x, dim=dim, keepdim=keepdim)
    return values


def enforce_unique_monotonic(
    times: torch.Tensor,
    eps: float = 1e-4,
    attention_mask: Optional[torch.Tensor] = None,
    prev_last_time: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if times.dim() != 2:
        raise ValueError(f"Expected 2D tensor [B, L], got shape {times.shape}")

    B, L = times.shape
    if L == 0:
        return times.clone()

    if L <= 1 and prev_last_time is None:
        if attention_mask is not None:
            valid_mask = attention_mask[:, -L:].to(device=times.device) != 0
            return torch.where(valid_mask, times, torch.zeros_like(times))
        return times.clone()

    orig_dtype = times.dtype
    x = times.to(torch.float64)
    valid_mask = None
    if attention_mask is not None:
        valid_mask = attention_mask[:, -L:].to(device=times.device) != 0
        x = x.masked_fill(~valid_mask, float("-inf"))

    if prev_last_time is not None:
        prev = prev_last_time.to(device=times.device, dtype=torch.float64)
        if prev.dim() == 0:
            prev = prev.view(1, 1).expand(B, 1)
        elif prev.dim() == 1:
            prev = prev.unsqueeze(1)
        elif prev.shape[1] > 1:
            prev = prev[:, -1:]
        if prev.shape[0] == 1 and B > 1:
            prev = prev.expand(B, 1)
        x_ext = torch.cat([prev, x], dim=1)
        offsets = torch.arange(L + 1, device=times.device, dtype=torch.float64).unsqueeze(0) * eps
        cum_shifted = torch.cummax(x_ext - offsets, dim=1).values
        out = (cum_shifted + offsets)[:, 1:]
    else:
        offsets = torch.arange(L, device=times.device, dtype=torch.float64).unsqueeze(0) * eps
        cum_shifted = torch.cummax(x - offsets, dim=1).values
        out = cum_shifted + offsets

    if valid_mask is not None:
        out = torch.where(valid_mask, out, torch.zeros_like(out))

    return out.to(orig_dtype)


def snap_values(t: torch.Tensor, snap: Optional[str] = "decimal", snap_step: float = 0.1):
    if snap is None or (isinstance(snap, str) and snap.lower() == "none"):
        return t

    if snap == "integer":
        return torch.round(t)

    if snap == "decimal":
        return torch.round(t / snap_step) * snap_step

    raise ValueError(f"Unknown snapping mode: {snap}")


# Compute strictly causal context-only time normalization statistics (t_min, median_dt/span).
def compute_time_norm_stats(
    time_values: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    scale_method: str = "span",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if scale_method not in ("span", "median_dt"):
        raise ValueError(f"Unsupported scale_method: {scale_method}. Expected 'span' or 'median_dt'.")

    t = time_values.to(torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(1)

    B, L = t.shape
    valid_mask = None
    if attention_mask is not None:
        cur_mask = attention_mask[:, -L:] if attention_mask.shape[1] > L else attention_mask
        valid_mask = cur_mask.to(device=t.device) != 0
        masked_time = t.masked_fill(~valid_mask, float("nan"))
        valid_len = valid_mask.sum(dim=1, keepdim=True).to(torch.float32)
    else:
        masked_time = t
        valid_len = torch.full((B, 1), float(L), device=t.device, dtype=torch.float32)

    t_min = safe_nanmin(masked_time, dim=1, keepdim=True)
    t_max = safe_nanmax(masked_time, dim=1, keepdim=True)

    has_valid = torch.isfinite(t_min) & torch.isfinite(t_max)
    t_min = torch.where(has_valid, t_min, torch.zeros_like(t_min))
    t_max = torch.where(has_valid, t_max, torch.zeros_like(t_max))

    span = t_max - t_min
    steps = (valid_len - 1.0).clamp(min=1.0)
    use_span = has_valid & (valid_len > 1.0) & (span > 1e-8)
    span_unit_step = torch.where(use_span, span / steps, torch.ones_like(span))

    if scale_method == "span" or L <= 1:
        return t_min, span_unit_step

    dt = t[:, 1:] - t[:, :-1]
    if valid_mask is not None:
        valid_pair = valid_mask[:, 1:] & valid_mask[:, :-1] & (dt > 1e-8)
    else:
        valid_pair = dt > 1e-8
    masked_dt = dt.masked_fill(~valid_pair, float("nan"))
    med_dt = torch.nanmedian(masked_dt, dim=1, keepdim=True).values
    use_med = has_valid & torch.isfinite(med_dt) & (med_dt > 1e-8)
    unit_step = torch.where(use_med, med_dt, span_unit_step)

    return t_min, unit_step


def apply_time_normalization(
    time_values: torch.Tensor,
    t_min: torch.Tensor,
    unit_step: torch.Tensor,
    alpha: float = 1.0,
    attention_mask: Optional[torch.Tensor] = None,
    snap: Optional[str] = "decimal",
    snap_step: float = 0.1,
    enforce_monotonic: bool = True,
    eps: float = 1e-4,
    prev_last_time: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_dim = time_values.dim()
    t = time_values.to(torch.float32)
    if orig_dim == 0:
        t = t.view(1, 1)
    elif orig_dim == 1:
        t = t.unsqueeze(1)

    B, L = t.shape
    t_min = t_min.to(device=t.device, dtype=torch.float32)
    unit_step = unit_step.to(device=t.device, dtype=torch.float32)
    if t_min.dim() == 1:
        t_min = t_min.unsqueeze(1)
    if unit_step.dim() == 1:
        unit_step = unit_step.unsqueeze(1)
    if t_min.shape[0] == 1 and B > 1:
        t_min = t_min.expand(B, 1)
    if unit_step.shape[0] == 1 and B > 1:
        unit_step = unit_step.expand(B, 1)

    t_scaled = ((t - t_min) / unit_step.clamp(min=1e-8)) * float(alpha)
    t_scaled = torch.nan_to_num(t_scaled, nan=0.0)

    cur_mask = None
    if attention_mask is not None:
        cur_mask = attention_mask[:, -L:] if attention_mask.shape[1] > L else attention_mask
        cur_mask = cur_mask.to(device=t.device)
        t_scaled = t_scaled.masked_fill(cur_mask == 0, 0.0)

    t_snapped = snap_values(t_scaled, snap=snap, snap_step=snap_step)
    if cur_mask is not None:
        t_snapped = t_snapped.masked_fill(cur_mask == 0, 0.0)

    if enforce_monotonic and (L > 1 or prev_last_time is not None):
        t_out = enforce_unique_monotonic(
            t_snapped,
            eps=eps,
            attention_mask=cur_mask,
            prev_last_time=prev_last_time,
        )
    else:
        t_out = t_snapped

    if orig_dim == 0:
        return t_out.reshape(()) if t_out.shape[0] == 1 else t_out.squeeze(1)
    if orig_dim == 1:
        return t_out.squeeze(1)
    return t_out


def normalize_time_for_ctrope(
    time_values: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    seq_length: Optional[int] = None,
    alpha: float = 1.0,
    snap: Optional[str] = "decimal",
    snap_step: float = 0.1,
    time_norm_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    enforce_monotonic: bool = True,
    scale_method: str = "span",
    prev_last_time: Optional[torch.Tensor] = None,
):
    t = time_values.to(torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(1)

    if time_norm_stats is not None:
        t_min, unit_step = time_norm_stats
    else:
        t_min, unit_step = compute_time_norm_stats(
            t,
            attention_mask=attention_mask,
            scale_method=scale_method,
        )

    L = t.shape[1]
    if attention_mask is not None:
        cur_mask = attention_mask[:, -L:] if attention_mask.shape[1] > L else attention_mask
        masked_time = t.masked_fill(cur_mask.to(device=t.device) == 0, float("nan"))
    else:
        masked_time = t
    t_max = safe_nanmax(masked_time, dim=1, keepdim=True)
    t_max = torch.where(torch.isfinite(t_max), t_max, t_min)

    t_fixed = apply_time_normalization(
        time_values=time_values,
        t_min=t_min,
        unit_step=unit_step,
        alpha=alpha,
        attention_mask=attention_mask,
        snap=snap,
        snap_step=snap_step,
        enforce_monotonic=enforce_monotonic,
        prev_last_time=prev_last_time,
    )

    return t_fixed, t_min, t_max


import calendar as _calendar
import datetime as _datetime
import math as _math
import numpy as _np

CALENDAR_FEATURE_DIM = 12
CALENDAR_PERIODS_SEC = (3600.0, 43200.0, 86400.0, 604800.0, 31556952.0)


def parse_scalar_timestamp_to_unix(val) -> Optional[float]:
    """Parse a single ISO string, datetime, or Unix epoch number into UTC Unix seconds (float64)."""
    if val is None:
        return None
    if isinstance(val, (bool, _np.bool_)):
        return None
    if isinstance(val, (int, float, _np.integer, _np.floating)):
        v = float(val)
        if not _math.isfinite(v):
            return None
        if abs(v) > 3e14:
            return v * 1e-9
        if abs(v) > 3e11:
            return v * 1e-3
        if abs(v) > 3e8:
            return v
        return None
    if isinstance(val, _datetime.datetime):
        if val.tzinfo is not None:
            return float(val.timestamp())
        return float(_calendar.timegm(val.utctimetuple())) + val.microsecond * 1e-6
    if isinstance(val, _datetime.date):
        return float(_calendar.timegm(val.timetuple()))
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            s_iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = _datetime.datetime.fromisoformat(s_iso)
            if dt.tzinfo is not None:
                return float(dt.timestamp())
            return float(_calendar.timegm(dt.utctimetuple())) + dt.microsecond * 1e-6
        except Exception:
            try:
                import pandas as _pd
                ts = _pd.Timestamp(s)
                if _pd.isna(ts):
                    return None
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                return float(ts.timestamp())
            except Exception:
                return None
    return None


# Parse ISO date strings, Unix s/ms/ns epochs, start_ts+offsets, or relative numeric arrays.
def parse_time_input_to_unix_and_rel(raw_time, start_ts=None):
    arr = _np.asarray(raw_time)
    if arr.size == 0:
        return _np.asarray([], dtype=_np.float64), None

    first = arr.flat[0]
    if arr.dtype.kind in ("U", "S", "O") and isinstance(first, (str, _datetime.date, _datetime.datetime)):
        parsed = [parse_scalar_timestamp_to_unix(x) for x in arr.tolist()]
        if all(p is not None and _math.isfinite(p) for p in parsed):
            unix_arr = _np.asarray(parsed, dtype=_np.float64)
            rel_arr = unix_arr - unix_arr[0]
            return rel_arr, unix_arr
        raise ValueError("Failed to parse one or more datetime entries in raw_time.")

    num = _np.asarray(raw_time, dtype=_np.float64)

    if start_ts is not None:
        base_u = parse_scalar_timestamp_to_unix(start_ts)
        if base_u is not None and _math.isfinite(base_u):
            unix_arr = base_u + (num - num[0])
            return num, unix_arr

    finite_vals = num[_np.isfinite(num)]
    if finite_vals.size > 0:
        min_abs = float(_np.min(_np.abs(finite_vals)))
        if min_abs > 3e14:
            unix_arr = num * 1e-9
            return unix_arr - unix_arr[0], unix_arr
        if min_abs > 3e11:
            unix_arr = num * 1e-3
            return unix_arr - unix_arr[0], unix_arr
        if min_abs > 3e8:
            unix_arr = num.copy()
            return unix_arr - unix_arr[0], unix_arr

    return num, None


# Build 12-dim float64 calendar features: sin/cos(1h,12h,24h,7d,365.2425d), log1p(dt_sec)/12, has_calendar.
def compute_calendar_features_np(
    unix_times_f64: Optional[_np.ndarray],
    dt_sec: Optional[float] = None,
    has_calendar: bool = True,
    shape: Optional[tuple] = None,
) -> _np.ndarray:
    if (not has_calendar) or (unix_times_f64 is None):
        out_shape = (shape if shape is not None else (0,)) + (CALENDAR_FEATURE_DIM,)
        return _np.zeros(out_shape, dtype=_np.float32)

    t = _np.asarray(unix_times_f64, dtype=_np.float64)
    out = _np.zeros(t.shape + (CALENDAR_FEATURE_DIM,), dtype=_np.float32)
    if t.size == 0:
        return out

    periods = _np.asarray(CALENDAR_PERIODS_SEC, dtype=_np.float64)
    rem = _np.remainder(t[..., None], periods)
    ang = (2.0 * _math.pi) * (rem / periods)
    out[..., 0:5] = _np.sin(ang).astype(_np.float32)
    out[..., 5:10] = _np.cos(ang).astype(_np.float32)

    if dt_sec is None or (not _math.isfinite(float(dt_sec))) or float(dt_sec) <= 0.0:
        if t.ndim == 1 and t.shape[0] >= 2:
            diffs = _np.diff(t)
            pos = diffs[diffs > 0]
            dt_val = float(_np.median(pos)) if pos.size > 0 else 1.0
        else:
            dt_val = 1.0
    else:
        dt_val = float(dt_sec)
    out[..., 10] = _np.float32(min(_math.log1p(max(dt_val, 0.0)) / 12.0, 2.0))
    out[..., 11] = _np.float32(1.0)
    return out
