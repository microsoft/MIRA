import torch
import numpy as np


def time_aware_collate_fn(batch, pad_value=0.0):
    batch = [b for b in batch if b is not None and b.get("input_ids") is not None]
    if len(batch) == 0:
        return {}

    max_len = max(len(b["input_ids"]) for b in batch)
    max_label_len = max(len(np.atleast_1d(b["labels"])) for b in batch)

    has_seq_next_time = False
    for item in batch:
        raw_nt = item.get("next_target_time_values", item.get("next_target_time_value", None))
        if raw_nt is not None:
            arr_nt = np.asarray(raw_nt)
            if arr_nt.ndim >= 1 and arr_nt.size > 1:
                has_seq_next_time = True
                break

    has_jump = any(item.get("jump_anchor_indices") is not None for item in batch)
    has_traj = any(item.get("traj_anchor_indices") is not None for item in batch)
    has_cal = any(item.get("calendar_features") is not None for item in batch)
    has_traj_cal = has_traj and any(item.get("traj_calendar_features") is not None for item in batch)
    cal_dim = (
        next(np.asarray(item["calendar_features"]).shape[-1] for item in batch if item.get("calendar_features") is not None)
        if has_cal else 12
    )
    max_traj_anchors = (
        max(len(np.atleast_1d(item["traj_anchor_indices"])) for item in batch if item.get("traj_anchor_indices") is not None)
        if has_traj else 0
    )
    max_traj_h = (
        max(np.asarray(item["traj_target_time_values"]).shape[-1] for item in batch if item.get("traj_target_time_values") is not None)
        if has_traj else 0
    )
    max_jumps = (
        max(
            len(np.atleast_1d(item["jump_anchor_indices"]))
            for item in batch
            if item.get("jump_anchor_indices") is not None
        )
        if has_jump
        else 0
    )

    padded_batch = {
        "input_ids": [],
        "time_values": [],
        "attention_mask": [],
        "labels": [],
        "loss_masks": [],
        "next_target_time_values": [],
    }
    if has_jump:
        padded_batch["jump_anchor_indices"] = []
        padded_batch["jump_target_time_values"] = []
        padded_batch["jump_labels"] = []
        padded_batch["jump_loss_masks"] = []
    if has_cal:
        padded_batch["calendar_features"] = []
    if has_traj:
        padded_batch["traj_anchor_indices"] = []
        padded_batch["traj_target_time_values"] = []
        padded_batch["traj_labels"] = []
        padded_batch["traj_loss_masks"] = []
        if has_traj_cal:
            padded_batch["traj_calendar_features"] = []

    for item in batch:
        input_ids = np.asarray(item["input_ids"], dtype=np.float32)
        time_values = np.asarray(item["time_values"], dtype=np.float32)
        attention_mask = np.asarray(item["attention_mask"], dtype=np.int64)
        labels = np.atleast_1d(np.asarray(item["labels"], dtype=np.float32))
        raw_loss_mask = item.get("loss_masks", item.get("loss_mask", np.ones_like(labels, dtype=np.float32)))
        loss_masks = np.atleast_1d(np.asarray(raw_loss_mask, dtype=np.float32))

        L = len(input_ids)
        pad_len = max_len - L
        label_pad_len = max_label_len - len(labels)

        pad_time_val = float(time_values[-1]) if len(time_values) > 0 else 0.0

        padded_batch["input_ids"].append(
            np.pad(input_ids, (0, pad_len), constant_values=pad_value)
        )
        padded_batch["time_values"].append(
            np.pad(time_values, (0, pad_len), constant_values=pad_time_val)
        )
        if has_cal:
            if item.get("calendar_features") is not None:
                cf = np.asarray(item["calendar_features"], dtype=np.float32)
                padded_batch["calendar_features"].append(
                    np.pad(cf, ((0, pad_len), (0, 0)), constant_values=0.0)
                )
            else:
                padded_batch["calendar_features"].append(np.zeros((max_len, cal_dim), dtype=np.float32))
        padded_batch["attention_mask"].append(
            np.pad(attention_mask, (0, pad_len), constant_values=0)
        )
        padded_batch["labels"].append(
            np.pad(labels, (0, label_pad_len), constant_values=pad_value)
        )
        padded_batch["loss_masks"].append(
            np.pad(loss_masks, (0, label_pad_len), constant_values=0.0)
        )

        raw_nt = item.get("next_target_time_values", item.get("next_target_time_value", None))
        if has_seq_next_time:
            if raw_nt is not None:
                nt_arr = np.atleast_1d(np.asarray(raw_nt, dtype=np.float32)).reshape(-1)
            else:
                if len(time_values) >= 2:
                    delta = float(time_values[-1] - time_values[-2])
                    nt_arr = np.concatenate([time_values[1:], np.array([pad_time_val + delta], dtype=np.float32)])
                else:
                    nt_arr = np.array([pad_time_val + 1.0], dtype=np.float32)
            nt_pad_len = max_len - len(nt_arr)
            if nt_pad_len > 0:
                nt_arr = np.pad(nt_arr, (0, nt_pad_len), constant_values=pad_time_val)
            elif nt_pad_len < 0:
                nt_arr = nt_arr[:max_len]
            padded_batch["next_target_time_values"].append(nt_arr)
        else:
            if raw_nt is not None:
                next_t = float(np.asarray(raw_nt).reshape(-1)[0])
            else:
                if len(time_values) >= 2:
                    delta = float(time_values[-1] - time_values[-2])
                    next_t = float(time_values[-1]) + delta
                elif len(time_values) == 1:
                    next_t = float(time_values[-1]) + 1.0
                else:
                    next_t = 1.0
            padded_batch["next_target_time_values"].append(next_t)

        if has_jump:
            if item.get("jump_anchor_indices") is not None:
                j_anc = np.atleast_1d(np.asarray(item["jump_anchor_indices"], dtype=np.int64)).reshape(-1)
                j_t = np.atleast_1d(np.asarray(item["jump_target_time_values"], dtype=np.float32)).reshape(-1)
                j_lbl = np.atleast_1d(np.asarray(item["jump_labels"], dtype=np.float32)).reshape(-1)
                j_msk = np.atleast_1d(np.asarray(item["jump_loss_masks"], dtype=np.float32)).reshape(-1)
                j_pad = max_jumps - len(j_anc)
                if j_pad > 0:
                    j_anc = np.pad(j_anc, (0, j_pad), constant_values=0)
                    j_t = np.pad(j_t, (0, j_pad), constant_values=pad_time_val)
                    j_lbl = np.pad(j_lbl, (0, j_pad), constant_values=pad_value)
                    j_msk = np.pad(j_msk, (0, j_pad), constant_values=0.0)
            else:
                j_anc = np.zeros(max_jumps, dtype=np.int64)
                j_t = np.full(max_jumps, pad_time_val, dtype=np.float32)
                j_lbl = np.full(max_jumps, pad_value, dtype=np.float32)
                j_msk = np.zeros(max_jumps, dtype=np.float32)

            padded_batch["jump_anchor_indices"].append(j_anc)
            padded_batch["jump_target_time_values"].append(j_t)
            padded_batch["jump_labels"].append(j_lbl)
            padded_batch["jump_loss_masks"].append(j_msk)

        if has_traj:
            if item.get("traj_anchor_indices") is not None:
                t_anc = np.atleast_1d(np.asarray(item["traj_anchor_indices"], dtype=np.int64)).reshape(-1)
                t_tm = np.atleast_2d(np.asarray(item["traj_target_time_values"], dtype=np.float32))
                t_lbl = np.atleast_2d(np.asarray(item["traj_labels"], dtype=np.float32))
                t_msk = np.atleast_2d(np.asarray(item["traj_loss_masks"], dtype=np.float32))
                m_pad = max_traj_anchors - len(t_anc)
                h_pad = max_traj_h - t_tm.shape[1]
                if m_pad > 0 or h_pad > 0:
                    t_anc = np.pad(t_anc, (0, m_pad), constant_values=0)
                    t_tm = np.pad(t_tm, ((0, m_pad), (0, h_pad)), constant_values=pad_time_val)
                    t_lbl = np.pad(t_lbl, ((0, m_pad), (0, h_pad)), constant_values=pad_value)
                    t_msk = np.pad(t_msk, ((0, m_pad), (0, h_pad)), constant_values=0.0)
            else:
                t_anc = np.zeros(max_traj_anchors, dtype=np.int64)
                t_tm = np.full((max_traj_anchors, max_traj_h), pad_time_val, dtype=np.float32)
                t_lbl = np.full((max_traj_anchors, max_traj_h), pad_value, dtype=np.float32)
                t_msk = np.zeros((max_traj_anchors, max_traj_h), dtype=np.float32)
            padded_batch["traj_anchor_indices"].append(t_anc)
            padded_batch["traj_target_time_values"].append(t_tm)
            padded_batch["traj_labels"].append(t_lbl)
            padded_batch["traj_loss_masks"].append(t_msk)
            if has_traj_cal:
                if item.get("traj_calendar_features") is not None:
                    tc = np.asarray(item["traj_calendar_features"], dtype=np.float32)
                    m_p = max_traj_anchors - tc.shape[0]
                    h_p = max_traj_h - tc.shape[1]
                    if m_p > 0 or h_p > 0:
                        tc = np.pad(tc, ((0, m_p), (0, h_p), (0, 0)), constant_values=0.0)
                else:
                    tc = np.zeros((max_traj_anchors, max_traj_h, cal_dim), dtype=np.float32)
                padded_batch["traj_calendar_features"].append(tc)

    next_t_tensor = (
        torch.tensor(np.stack(padded_batch["next_target_time_values"]), dtype=torch.float32)
        if has_seq_next_time
        else torch.tensor(padded_batch["next_target_time_values"], dtype=torch.float32)
    )

    collated_batch = {
        "input_ids": torch.tensor(np.stack(padded_batch["input_ids"]), dtype=torch.float32),
        "time_values": torch.tensor(np.stack(padded_batch["time_values"]), dtype=torch.float32),
        "attention_mask": torch.tensor(np.stack(padded_batch["attention_mask"]), dtype=torch.long),
        "labels": torch.tensor(np.stack(padded_batch["labels"]), dtype=torch.float32),
        "loss_masks": torch.tensor(np.stack(padded_batch["loss_masks"]), dtype=torch.float32),
        "next_target_time_values": next_t_tensor,
    }

    if has_jump:
        collated_batch["jump_anchor_indices"] = torch.tensor(
            np.stack(padded_batch["jump_anchor_indices"]), dtype=torch.long
        )
        collated_batch["jump_target_time_values"] = torch.tensor(
            np.stack(padded_batch["jump_target_time_values"]), dtype=torch.float32
        )
        collated_batch["jump_labels"] = torch.tensor(
            np.stack(padded_batch["jump_labels"]), dtype=torch.float32
        )
        collated_batch["jump_loss_masks"] = torch.tensor(
            np.stack(padded_batch["jump_loss_masks"]), dtype=torch.float32
        )

    if has_cal:
        collated_batch["calendar_features"] = torch.tensor(
            np.stack(padded_batch["calendar_features"]), dtype=torch.float32
        )
    if has_traj:
        collated_batch["traj_anchor_indices"] = torch.tensor(
            np.stack(padded_batch["traj_anchor_indices"]), dtype=torch.long
        )
        collated_batch["traj_target_time_values"] = torch.tensor(
            np.stack(padded_batch["traj_target_time_values"]), dtype=torch.float32
        )
        collated_batch["traj_labels"] = torch.tensor(
            np.stack(padded_batch["traj_labels"]), dtype=torch.float32
        )
        collated_batch["traj_loss_masks"] = torch.tensor(
            np.stack(padded_batch["traj_loss_masks"]), dtype=torch.float32
        )
        if has_traj_cal:
            collated_batch["traj_calendar_features"] = torch.tensor(
                np.stack(padded_batch["traj_calendar_features"]), dtype=torch.float32
            )

    return collated_batch
