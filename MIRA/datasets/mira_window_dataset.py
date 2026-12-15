#!/usr/bin/env python
# -*- coding:utf-8 _*-
import random
from typing import Optional

import numpy as np
from MIRA.models.utils_time_normalization import compute_calendar_features_np, CALENDAR_FEATURE_DIM
from tqdm import tqdm
from MIRA.datasets.ts_dataset import TimeSeriesDataset
from torch.utils.data import Dataset
from transformers.utils import logging
from numpy.lib.stride_tricks import sliding_window_view


logger = logging.get_logger(__name__)

class TimeAwareWindowDataset(Dataset):
    def __init__(self,
                 dataset: TimeSeriesDataset,
                 context_length: int,
                 prediction_length: int = 0,
                 time_normalizer=None,
                 min_valid_history: int = 1,
                 normalization_method: Optional[str] = None,
                 dense_ode_supervision: bool = False,
                 ode_num_jump_targets: int = 0,
                 ode_max_jump_steps: int = 8,
                 ode_traj_anchors: int = 0,
                 ode_traj_horizon: int = 0,
                 aug_drop_prob: float = 0.0,
                 aug_drop_prob_max: float = 0.0,
                 aug_block_mask_prob: float = 0.0,
                 aug_block_max_ratio: float = 0.25,
                 aug_time_scale_jitter: float = 0.0,
                 aug_multilen_crop_prob: float = 0.0,
                 aug_traj_skip_prob: float = 0.0,
                 allow_short_sequences: bool = False,
                 direct_horizon_length: int = 0,
                 window_stride: int = 1,
                 causal_traj_norm: bool = False,
                 use_calendar_features: bool = False,
                 calendar_dropout_prob: float = 0.0,
                 ):

        self.source_dataset = dataset
        self.allow_short_sequences = bool(allow_short_sequences)
        self.window_stride = max(1, int(window_stride))
        self.direct_horizon_length = int(direct_horizon_length)
        self.context_length = context_length
        self.time_normalizer = time_normalizer
        self.min_valid_history = int(min_valid_history)
        self.normalization_method = (
            normalization_method.lower() if isinstance(normalization_method, str) else None
        )
        if self.normalization_method in (None, "none"):
            self.normalization_method = None
        elif self.normalization_method not in ("zero", "max"):
            raise ValueError(f"Unknown normalization_method: {normalization_method}")

        self.dense_ode_supervision = bool(dense_ode_supervision)
        self.ode_num_jump_targets = int(ode_num_jump_targets)
        self.ode_max_jump_steps = int(ode_max_jump_steps)
        self.ode_traj_anchors = int(ode_traj_anchors)
        self.ode_traj_horizon = int(ode_traj_horizon)
        if self.ode_traj_anchors < 0 or self.ode_traj_horizon < 0:
            raise ValueError("ode_traj_anchors and ode_traj_horizon must be >= 0")
        if self.ode_num_jump_targets < 0:
            raise ValueError(f"ode_num_jump_targets must be >= 0, got {ode_num_jump_targets}")
        if self.ode_num_jump_targets > 0 and self.ode_max_jump_steps < 2:
            raise ValueError(f"ode_max_jump_steps must be >= 2 when ode_num_jump_targets > 0, got {ode_max_jump_steps}")

        self.aug_drop_prob = float(aug_drop_prob)
        self.aug_drop_prob_max = float(aug_drop_prob_max)
        if not (0.0 <= self.aug_drop_prob_max < 1.0):
            raise ValueError(f"aug_drop_prob_max must be in [0, 1), got {aug_drop_prob_max}")
        self.aug_block_mask_prob = float(aug_block_mask_prob)
        self.aug_block_max_ratio = float(aug_block_max_ratio)
        self.aug_time_scale_jitter = float(aug_time_scale_jitter)
        if not (0.0 <= self.aug_drop_prob < 1.0):
            raise ValueError(f"aug_drop_prob must be in [0, 1), got {aug_drop_prob}")
        if not (0.0 <= self.aug_block_mask_prob <= 1.0):
            raise ValueError(f"aug_block_mask_prob must be in [0, 1], got {aug_block_mask_prob}")
        if not (0.0 <= self.aug_block_max_ratio < 1.0):
            raise ValueError(f"aug_block_max_ratio must be in [0, 1), got {aug_block_max_ratio}")
        if self.aug_time_scale_jitter < 0.0:
            raise ValueError(f"aug_time_scale_jitter must be >= 0, got {aug_time_scale_jitter}")
        self.aug_multilen_crop_prob = float(aug_multilen_crop_prob)
        self.aug_traj_skip_prob = float(aug_traj_skip_prob)
        self.causal_traj_norm = bool(causal_traj_norm)
        self.use_calendar_features = bool(use_calendar_features)
        self.calendar_dropout_prob = float(calendar_dropout_prob)
        if not (0.0 <= self.aug_multilen_crop_prob <= 1.0):
            raise ValueError(f"aug_multilen_crop_prob must be in [0, 1], got {aug_multilen_crop_prob}")
        if not (0.0 <= self.aug_traj_skip_prob <= 1.0):
            raise ValueError(f"aug_traj_skip_prob must be in [0, 1], got {aug_traj_skip_prob}")

        self.raw_window_size = context_length + 1

        min_valid_points = max(2, int(self.min_valid_history) + 1)
        logger.info("Precomputing valid windows for Autoregressive training...")
        self.valid_windows = []
        num_sequences = len(self.source_dataset)
        iterator = tqdm(range(num_sequences), total=num_sequences, desc="Finding Valid AR Windows") if 'tqdm' in globals() else range(num_sequences)

        for seq_idx in iterator:
            try:
                raw = getattr(self.source_dataset, 'data', None)
                item = raw[seq_idx] if raw is not None else self.source_dataset[seq_idx]

                if isinstance(item, dict):
                    mask = item.get('mask', None)
                    if mask is None:
                        seq_arr = item.get('sequence', item.get('values'))
                        seq_len = len(seq_arr) if seq_arr is not None else 0
                    else:
                        mask = np.asarray(mask, dtype=np.int8)
                        seq_len = len(mask)
                else:
                    seq_len = len(item)
                    mask = None

                if seq_len < self.raw_window_size:
                    if self.allow_short_sequences and seq_len >= min_valid_points:
                        self.valid_windows.append((np.int32(seq_idx), np.int32(0)))
                    continue

                if mask is None:
                    valid_starts = np.arange(0, seq_len - self.raw_window_size + 1,
                                             self.window_stride, dtype=np.int32)
                else:
                    view = sliding_window_view(mask, self.raw_window_size)
                    valid_starts = np.where(view.sum(axis=1) >= min_valid_points)[0]
                    if self.window_stride > 1:
                        valid_starts = valid_starts[::self.window_stride]
                    valid_starts = valid_starts.astype(np.int32)

                self.valid_windows.extend(
                    zip(
                        np.full(len(valid_starts), seq_idx, dtype=np.int32),
                        valid_starts
                    )
                )
            except Exception as e:
                logger.exception(f"seq_idx {seq_idx}: {e}")
        if not self.valid_windows:
            raise ValueError(f"No valid AR windows found with context_length={context_length}, "
                             f"and min_valid_history={self.min_valid_history}. "
                             f"Check sequence lengths ({num_sequences} sequences processed) and data validity (masks).")
        logger.info(f"Found {len(self.valid_windows)} potential valid AR windows.")


    def __len__(self):
        return len(self.valid_windows)

    def __getitem__(self, idx):
        seq_idx, start_idx = self.valid_windows[idx]
        
        try:
            item = self.source_dataset[seq_idx]
            if not isinstance(item, dict) or not all(k in item for k in ['sequence', 'time', 'mask']):
                 if isinstance(item, (np.ndarray, list)): 
                     raw_sequence_full = np.array(item, dtype=np.float32)
                     raw_time_full = np.arange(len(raw_sequence_full), dtype=np.float32)
                     raw_mask_full = np.ones(len(raw_sequence_full), dtype=np.int32)
                     end_idx = start_idx + self.raw_window_size
                     if end_idx > len(raw_sequence_full) and not self.allow_short_sequences:
                         raise IndexError(f"Calculated end_idx {end_idx} exceeds generated sequence length {len(raw_sequence_full)}")
                     raw_sequence_window = raw_sequence_full[start_idx:end_idx]
                     raw_time_window = raw_time_full[start_idx:end_idx]
                     raw_mask_window = raw_mask_full[start_idx:end_idx]
                 else:
                      raise TypeError(f"Item from source_dataset at index {seq_idx} is not a dict or sequence array.")
            else:
                end_idx = start_idx + self.raw_window_size 
                raw_sequence_window = item['sequence'][start_idx:end_idx]
                raw_time_window = item['time'][start_idx:end_idx]
                raw_mask_window = item['mask'][start_idx:end_idx]

        except IndexError as e:
             logger.error(f"IndexError accessing data for window idx {idx} (seq_idx={seq_idx}, start_idx={start_idx}): {e}")
             raise e 
        except Exception as e:
             logger.error(f"Unexpected error accessing data for window idx {idx} (seq_idx={seq_idx}, start_idx={start_idx}): {e}")
             raise e

        valid_indices = np.asarray(raw_mask_window) == 1
        valid_sequence = np.asarray(raw_sequence_window, dtype=np.float32)[valid_indices]
        valid_time_raw_f64 = np.asarray(raw_time_window, dtype=np.float64)[valid_indices]
        valid_time_abs = valid_time_raw_f64.astype(np.float32)
        raw_start_ts = item.get('start_ts', float('nan')) if isinstance(item, dict) else float('nan')
        has_cal_raw = (
            self.use_calendar_features
            and raw_start_ts is not None
            and np.isfinite(float(raw_start_ts))
            and abs(float(raw_start_ts)) > 3e8
        )
        valid_unix_f64 = (float(raw_start_ts) + valid_time_raw_f64) if has_cal_raw else None


        if len(valid_sequence) < 2:
             logger.debug(f"Skipping window {idx} (seq={seq_idx}, start={start_idx}) due to insufficient valid points ({len(valid_sequence)} < 2).")
             return None
        if not (np.isfinite(valid_sequence).all() and np.isfinite(valid_time_abs).all()):
             return None


        valid_time_norm = valid_time_abs
        if self.time_normalizer is not None:
            try:
                 if len(valid_time_abs) > 0:
                    valid_time_norm = np.asarray(
                        self.time_normalizer.transform(valid_time_abs.reshape(-1, 1)).flatten(),
                        dtype=np.float32,
                    )
            except Exception as e:
                 logger.error(f"Error applying time normalizer for window idx {idx}: {e}. Using original times.")
                 valid_time_norm = valid_time_abs

        min_keep_ctx = max(1, self.min_valid_history)

        if self.aug_block_mask_prob > 0.0 and self.aug_block_max_ratio > 0.0:
            n_ctx = len(valid_sequence) - 1
            max_removable = n_ctx - min_keep_ctx
            max_block = min(max_removable, int(np.floor(n_ctx * self.aug_block_max_ratio)), n_ctx - 1)
            if max_block >= 1 and float(np.random.random()) < self.aug_block_mask_prob:
                block_len = int(np.random.randint(1, max_block + 1))
                block_start = int(np.random.randint(1, n_ctx - block_len + 1))
                keep = np.ones(len(valid_sequence), dtype=bool)
                keep[block_start : block_start + block_len] = False
                valid_sequence = valid_sequence[keep]
                valid_time_norm = valid_time_norm[keep]
                if valid_unix_f64 is not None:
                    valid_unix_f64 = valid_unix_f64[keep]

        eff_drop_prob = self.aug_drop_prob
        if self.aug_drop_prob_max > self.aug_drop_prob:
            eff_drop_prob = 0.0 if (float(np.random.random()) < 0.5) else float(np.random.uniform(self.aug_drop_prob, self.aug_drop_prob_max))
        if eff_drop_prob > 0.0:
            n_ctx = len(valid_sequence) - 1
            max_removable = n_ctx - min_keep_ctx
            if max_removable > 0 and n_ctx > 1:
                drop_candidates = np.where(np.random.random(n_ctx - 1) < eff_drop_prob)[0] + 1
                if len(drop_candidates) > max_removable:
                    drop_candidates = np.random.choice(drop_candidates, size=max_removable, replace=False)
                if len(drop_candidates) > 0:
                    keep = np.ones(len(valid_sequence), dtype=bool)
                    keep[drop_candidates] = False
                    valid_sequence = valid_sequence[keep]
                    valid_time_norm = valid_time_norm[keep]
                    if valid_unix_f64 is not None:
                        valid_unix_f64 = valid_unix_f64[keep]

        use_cal_sample = (valid_unix_f64 is not None)
        if use_cal_sample and self.calendar_dropout_prob > 0.0 and float(np.random.random()) < self.calendar_dropout_prob:
            use_cal_sample = False
        if self.aug_time_scale_jitter > 0.0 and (not use_cal_sample):
            scale_factor = float(
                np.exp(np.random.uniform(-self.aug_time_scale_jitter, self.aug_time_scale_jitter))
            )
            valid_time_norm = (valid_time_norm.astype(np.float64) * scale_factor).astype(np.float32)

        if self.aug_multilen_crop_prob > 0.0 and len(valid_sequence) > 64 and float(np.random.random()) < self.aug_multilen_crop_prob:
            crop_candidates = [c_len for c_len in (36, 68, 132, 260, 516) if c_len < len(valid_sequence) - 1]
            if crop_candidates:
                crop_len = int(crop_candidates[int(np.random.randint(0, len(crop_candidates)))])
                crop_offset = int(np.random.randint(0, len(valid_sequence) - crop_len + 1))
                valid_sequence = valid_sequence[crop_offset : crop_offset + crop_len]
                valid_time_norm = valid_time_norm[crop_offset : crop_offset + crop_len]
                if valid_unix_f64 is not None:
                    valid_unix_f64 = valid_unix_f64[crop_offset : crop_offset + crop_len]

        norm_seq_f64 = valid_sequence.astype(np.float64)
        context_raw = norm_seq_f64[:-1]
        causal_boundary = None
        if self.direct_horizon_length > 0:
            n_stat = len(norm_seq_f64) - self.direct_horizon_length
            if n_stat >= max(2, self.direct_horizon_length):
                context_raw = norm_seq_f64[:n_stat]
        # Strictly causal window normalization computed before the forecast horizon to prevent target leakage.
        elif (
            self.causal_traj_norm
            and self.ode_traj_horizon > 0
            and len(norm_seq_f64) >= self.ode_traj_horizon + max(64, self.min_valid_history)
        ):
            n_stat = len(norm_seq_f64) - self.ode_traj_horizon
            cand_ctx = norm_seq_f64[:n_stat]
            cand_mean = float(cand_ctx.mean())
            cand_std = float(cand_ctx.std())
            if np.isfinite(cand_mean) and np.isfinite(cand_std) and cand_std >= 1e-4:
                max_z = float(np.abs((norm_seq_f64 - cand_mean) / cand_std).max())
                if max_z <= 12.0:
                    context_raw = cand_ctx
                    causal_boundary = n_stat - 1
        if self.normalization_method == "zero":
            mean_val = float(context_raw.mean())
            std_val = float(context_raw.std())
            if not np.isfinite(std_val) or std_val < 1e-6:
                std_val = 1.0
            if not np.isfinite(mean_val):
                return None
            norm_sequence = ((norm_seq_f64 - mean_val) / std_val).astype(np.float32)
        elif self.normalization_method == "max":
            max_abs = float(np.abs(context_raw).max())
            if not np.isfinite(max_abs) or max_abs < 1e-6:
                max_abs = 1.0
            norm_sequence = (norm_seq_f64 / max_abs).astype(np.float32)
        else:
            norm_sequence = norm_seq_f64.astype(np.float32)
        if not np.isfinite(norm_sequence).all():
            return None

        input_ids = norm_sequence[:-1].astype(np.float32)
        time_values = valid_time_norm[:-1].astype(np.float32)
        current_length = len(input_ids)
        attention_mask = np.ones(current_length, dtype=np.int32)

        if self.dense_ode_supervision:
            labels = norm_sequence[1:].astype(np.float32)
            next_target_time_value = valid_time_norm[1:].astype(np.float32)
            loss_mask = np.ones(current_length, dtype=np.int32)
            min_start = max(0, self.min_valid_history - 1)
            if min_start > 0:
                loss_mask[: min(min_start, current_length)] = 0
        else:
            labels = np.array([norm_sequence[-1]], dtype=np.float32)
            loss_mask = np.ones(1, dtype=np.int32)
            next_target_time_value = np.float32(valid_time_norm[-1])

        cal_all = None
        if self.use_calendar_features:
            if use_cal_sample and valid_unix_f64 is not None and len(valid_unix_f64) == len(norm_sequence):
                ctx_t_end = (causal_boundary + 1) if causal_boundary is not None else max(2, len(valid_unix_f64) - 1)
                ctx_diffs = np.diff(valid_unix_f64[:ctx_t_end])
                pos_diffs = ctx_diffs[ctx_diffs > 0]
                dt_sec_val = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
                cal_all = compute_calendar_features_np(valid_unix_f64, dt_sec=dt_sec_val, has_calendar=True)
            else:
                cal_all = np.zeros((len(norm_sequence), CALENDAR_FEATURE_DIM), dtype=np.float32)

        sample = {
            'input_ids': input_ids,
            'time_values': time_values,
            'attention_mask': attention_mask,
            'labels': labels,
            'loss_masks': loss_mask,
            'next_target_time_values': next_target_time_value,
        }
        if cal_all is not None:
            sample['calendar_features'] = cal_all[:-1]

        if self.ode_num_jump_targets > 0:
            K = self.ode_num_jump_targets
            jump_anchor_indices = np.zeros(K, dtype=np.int64)
            jump_target_time_values = np.full(K, float(valid_time_norm[-1]), dtype=np.float32)
            jump_labels = np.zeros(K, dtype=np.float32)
            jump_loss_masks = np.zeros(K, dtype=np.float32)

            min_anchor = max(0, self.min_valid_history - 1)
            max_anchor = current_length - 2
            if max_anchor >= min_anchor:
                for k in range(K):
                    a = int(np.random.randint(min_anchor, max_anchor + 1))
                    j_hi = min(a + self.ode_max_jump_steps, current_length)
                    j = int(np.random.randint(a + 2, j_hi + 1))
                    jump_anchor_indices[k] = a
                    jump_target_time_values[k] = float(valid_time_norm[j])
                    jump_labels[k] = float(norm_sequence[j])
                    jump_loss_masks[k] = 1.0

            sample['jump_anchor_indices'] = jump_anchor_indices
            sample['jump_target_time_values'] = jump_target_time_values
            sample['jump_labels'] = jump_labels
            sample['jump_loss_masks'] = jump_loss_masks

        if self.ode_traj_anchors > 0 and self.ode_traj_horizon > 0:
            M = self.ode_traj_anchors
            H = self.ode_traj_horizon
            traj_anchor_indices = np.zeros(M, dtype=np.int64)
            traj_target_time_values = np.full((M, H), float(valid_time_norm[-1]), dtype=np.float32)
            traj_labels = np.zeros((M, H), dtype=np.float32)
            traj_loss_masks = np.zeros((M, H), dtype=np.float32)
            traj_cal_feats = np.zeros((M, H, CALENDAR_FEATURE_DIM), dtype=np.float32) if cal_all is not None else None

            min_anchor = max(0, self.min_valid_history - 1)
            max_full_anchor = current_length - H
            max_any_anchor = current_length - 1
            if max_any_anchor >= min_anchor:
                hi = max_full_anchor if max_full_anchor >= min_anchor else max_any_anchor
                for m in range(M):
                    if m == 0 and causal_boundary is not None and min_anchor <= causal_boundary <= hi:
                        a = int(causal_boundary)
                    else:
                        a = int(np.random.randint(min_anchor, hi + 1))
                    traj_anchor_indices[m] = a
                    if self.aug_traj_skip_prob > 0.0 and (current_length - a) >= 2 * H and float(np.random.random()) < self.aug_traj_skip_prob:
                        steps = np.random.randint(1, 4, size=H)
                        rel_idxs = a + np.cumsum(steps)
                        valid_rel = rel_idxs[rel_idxs <= current_length]
                        avail = int(len(valid_rel))
                        if avail > 0:
                            traj_target_time_values[m, :avail] = valid_time_norm[valid_rel]
                            traj_labels[m, :avail] = norm_sequence[valid_rel]
                            traj_loss_masks[m, :avail] = 1.0
                            if traj_cal_feats is not None:
                                traj_cal_feats[m, :avail] = cal_all[valid_rel]
                            if avail < H:
                                traj_target_time_values[m, avail:] = valid_time_norm[valid_rel[-1]]
                    else:
                        avail = min(H, current_length - a)
                        if avail > 0:
                            traj_target_time_values[m, :avail] = valid_time_norm[a + 1 : a + 1 + avail]
                            traj_labels[m, :avail] = norm_sequence[a + 1 : a + 1 + avail]
                            traj_loss_masks[m, :avail] = 1.0
                            if traj_cal_feats is not None:
                                traj_cal_feats[m, :avail] = cal_all[a + 1 : a + 1 + avail]
                            if avail < H:
                                traj_target_time_values[m, avail:] = valid_time_norm[a + avail]

            sample['traj_anchor_indices'] = traj_anchor_indices
            sample['traj_target_time_values'] = traj_target_time_values
            sample['traj_labels'] = traj_labels
            sample['traj_loss_masks'] = traj_loss_masks
            if traj_cal_feats is not None:
                sample['traj_calendar_features'] = traj_cal_feats

        return sample

class MIRAWindowDataset:
    def __init__(self, dataset: TimeSeriesDataset, context_length: int, prediction_length: int = 0, **kwrags):
        self.dataset = dataset
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.window_size = context_length + prediction_length
        self.window_size_plus_one = self.window_size + 1

        num_seqs = len(self.dataset)
        iterator = range(num_seqs)
        try:
            iterator = tqdm(iterator, total=num_seqs)
        except ImportError:
            pass
        self.sub_seq_indexes = []
        for seq_idx in iterator:
            n_points = self.dataset.get_sequence_length_by_idx(seq_idx)
            if n_points < 2:
                continue
            for offset_idx in range(0, n_points, self.window_size):
                self.sub_seq_indexes.append((seq_idx, offset_idx))

    def __len__(self):
        return len(self.sub_seq_indexes)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, seq_idx):
        seq_i, offset_i = self.sub_seq_indexes[seq_idx]
        item = self.dataset[seq_i]
        if isinstance(item, dict):
            raw_seq = item['sequence']
            raw_time = item.get('time', None)
        else:
            raw_seq = item
            raw_time = None

        seq = np.array(raw_seq[offset_i: offset_i + self.window_size_plus_one], dtype=np.float32)
        valid_len = len(seq) - 1
        loss_mask = np.ones(valid_len, dtype=np.int32)
        attention_mask = np.ones(valid_len, dtype=np.int32)

        if raw_time is not None:
            t_slice = np.array(raw_time[offset_i: offset_i + valid_len], dtype=np.float32)
        else:
            t_slice = np.arange(valid_len, dtype=np.float32)

        n_pad = self.window_size_plus_one - len(seq)
        if n_pad > 0:
            pad_t = float(t_slice[-1]) if len(t_slice) > 0 else 0.0
            seq = np.pad(seq, (0, n_pad), 'constant', constant_values=0)
            loss_mask = np.pad(loss_mask, (0, n_pad), 'constant', constant_values=0)
            attention_mask = np.pad(attention_mask, (0, n_pad), 'constant', constant_values=0)
            t_slice = np.pad(t_slice, (0, n_pad), 'constant', constant_values=pad_t)

        return {
            'input_ids': seq[:-1],
            'time_values': t_slice,
            'attention_mask': attention_mask,
            'labels': seq[1:],
            'loss_masks': loss_mask,
        }

class UniversalMIRAWindowDataset:
    def __init__(self, dataset: TimeSeriesDataset, context_length: int, prediction_length: int = 0,
                 shuffle: bool = False):
        self.dataset = dataset
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.window_size = context_length + prediction_length

        self.window_info_list = []
        n_seqs = len(self.dataset)

        cur_window_info = []
        num_cur_remaining_points = self.window_size

        iterator = range(n_seqs)
        if shuffle:
            iterator = list(iterator)
            random.shuffle(iterator)

        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, total=n_seqs)
        except ImportError:
            pass

        for seq_idx in iterator:
            seq_len = self.dataset.get_sequence_length_by_idx(seq_idx)
            remaining_seq_len = seq_len
            while remaining_seq_len > 0:
                if remaining_seq_len < num_cur_remaining_points:
                    cur_window_info.append(
                        (seq_idx, seq_len - remaining_seq_len, remaining_seq_len)
                    )

                    num_cur_remaining_points -= remaining_seq_len
                    remaining_seq_len = 0
                else:
                    cur_window_info.append(
                        (seq_idx, seq_len - remaining_seq_len, num_cur_remaining_points)
                    )

                    remaining_seq_len -= num_cur_remaining_points
                    self.window_info_list.append(cur_window_info)

                    num_cur_remaining_points = self.window_size
                    cur_window_info = []

        if num_cur_remaining_points > 0:
            pass

    def __len__(self):
        return len(self.window_info_list)

    def __getitem__(self, window_idx):
        window_info = self.window_info_list[window_idx]
        seq = []
        for seq_idx, start_idx_in_seq, offset in window_info:
            item = self.dataset[seq_idx]
            raw_seq = item['sequence'] if isinstance(item, dict) else item
            part_seq = raw_seq[start_idx_in_seq: start_idx_in_seq + offset]
            seq.append(part_seq)
        if len(seq) == 1:
            seq = seq[0]
            if not isinstance(seq, np.ndarray):
                seq = np.array(seq, dtype=np.float32)
            else:
                seq = seq.astype(np.float32)
        else:
            seq = np.concatenate(seq, axis=0, dtype=np.float32)
        return {
            'input_ids': seq[:-1],
            'labels': seq[1:],
        }
