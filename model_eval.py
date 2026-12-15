# Copyright (c) Microsoft
# Licensed under MIT

import argparse
import json

import torch
import torch.nn.functional as F

from MIRA.models.modeling_mira import MIRAForPrediction
from MIRA.models.mira_inference import (
    compute_context_value_stats,
    mira_predict_autoregressive_norm,
)


def load_jsonl_timeseries(jsonl_path):
    seqs, times = [], []
    with open(jsonl_path, "r") as f:
        for line in f:
            obj = json.loads(line)
            seqs.append(torch.tensor(obj["sequence"], dtype=torch.float32))
            times.append(torch.tensor(obj["time"], dtype=torch.float32))
    return seqs, times


def mira_predict_autoreg_norm(
    model,
    values,
    raw_times,
    C,
    P,
    mean=None,
    std=None,
    use_cache=True,
    use_ode=True,
):
    return mira_predict_autoregressive_norm(
        model=model,
        values=values,
        times=raw_times,
        context_len=C,
        pred_len=P,
        mean=mean,
        std=std,
        use_cache=use_cache,
        use_ode=use_ode,
    )


def evaluate_one_window(
    model,
    seq,
    times,
    C,
    P,
    mean=None,
    std=None,
    use_cache=True,
    use_ode=True,
):
    """Evaluate one window (batch size = 1) using strictly causal context statistics."""
    device = next(model.parameters()).device

    T = len(seq)
    if T < C + P:
        return None, None

    hist = seq[:C + P].to(device=device, dtype=torch.float32)
    t_hist = times[:C + P].to(device=device, dtype=torch.float32)

    if mean is None or std is None:
        ctx_mean, ctx_std = compute_context_value_stats(hist[:C].unsqueeze(0))
        mean = ctx_mean if mean is None else mean.to(device)
        std = ctx_std if std is None else std.to(device)
    else:
        mean = mean.to(device)
        std = std.to(device)

    pred = mira_predict_autoreg_norm(
        model,
        hist.unsqueeze(0),
        t_hist.unsqueeze(0),
        C,
        P,
        mean=mean,
        std=std,
        use_cache=use_cache,
        use_ode=use_ode,
    )

    gt = hist[C:C + P]

    rmse = torch.sqrt(F.mse_loss(pred, gt)).item()
    mae = F.l1_loss(pred, gt).item()
    return rmse, mae


def rolling_eval_dataset(model, seq_list, time_list, settings, use_cache=True, use_ode=True):
    results = {}

    for C, P in settings:
        rmses, maes = [], []

        for seq, tms in zip(seq_list, time_list):
            if len(seq) < C + P:
                continue

            rmse, mae = evaluate_one_window(
                model,
                seq,
                tms,
                C,
                P,
                mean=None,
                std=None,
                use_cache=use_cache,
                use_ode=use_ode,
            )
            if rmse is not None:
                rmses.append(rmse)
                maes.append(mae)

        results[(C, P)] = {
            "rmse": sum(rmses) / len(rmses) if rmses else float("nan"),
            "mae": sum(maes) / len(maes) if maes else float("nan"),
            "n": len(rmses),
        }

        print(f"{C}->{P} | N={len(rmses)} | RMSE={results[(C,P)]['rmse']:.4f} | MAE={results[(C,P)]['mae']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_cache", action="store_true", help="Disable KV-cache during autoregressive rollout.")
    parser.add_argument("--disable_ode", action="store_true", help="Skip Terminal ODE extrapolation (pass next_target_time_values=None).")
    args = parser.parse_args()

    print("[INFO] Loading model:", args.model)
    model = MIRAForPrediction.from_pretrained(args.model).to(args.device)
    model.eval()

    print("[INFO] Loading dataset:", args.data)
    seq_list, time_list = load_jsonl_timeseries(args.data)
    print("Loaded:", len(seq_list), "series")

    settings = [
        (48, 24),
        (72, 36),
        (96, 48),
        (128, 64),
    ]

    results = rolling_eval_dataset(
        model,
        seq_list,
        time_list,
        settings,
        use_cache=not args.no_cache,
        use_ode=not args.disable_ode,
    )

    print("\n===== FINAL SUMMARY =====")
    for (C, P), info in results.items():
        print(f"{C}->{P}: RMSE={info['rmse']:.4f}, MAE={info['mae']:.4f}, N={info['n']}")


if __name__ == "__main__":
    main()
