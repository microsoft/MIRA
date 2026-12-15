import json
import os
import tempfile
import unittest

import numpy as np
import torch

from MIRA.datasets.benchmark_dataset import GeneralEvalDataset
from MIRA.datasets.mira_dataset import MIRADataset
from MIRA.datasets.mira_window_dataset import MIRAWindowDataset, TimeAwareWindowDataset
from MIRA.datasets.time_utils import time_aware_collate_fn
from MIRA.datasets.timeawared_dataset import TimeAwareJSONLDataset
from MIRA.models.configuration_mira import MIRAConfig
from MIRA.models.mira_inference import (
    compute_context_value_stats,
    mira_evaluate_one_window_norm,
    mira_predict_autoregressive_norm,
    mira_predict_direct_norm,
)
from MIRA.models.modeling_mira import (
    ContinuousTimeRotaryEmbedding,
    MIRAForPrediction,
    MIRAModel,
    MIRARotaryEmbedding,
    is_torchdiffeq_available,
    load_balancing_loss_func,
)
from MIRA.trainer.hf_trainer import MIRATrainer, MIRATrainingArguments
from MIRA.models.utils_time_normalization import (
    apply_time_normalization,
    compute_time_norm_stats,
    enforce_unique_monotonic,
    normalize_time_for_ctrope,
)


def _tiny_config(**overrides) -> MIRAConfig:
    cfg = dict(
        input_size=1,
        hidden_size=32,
        intermediate_size=64,
        horizon_lengths=[1],
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts_per_tok=2,
        num_experts=4,
        use_dense=False,
        apply_aux_loss=True,
        time_aware_rotary=True,
        time_scale=1.0,
        use_terminal_ode=is_torchdiffeq_available,
        ode_func_hidden_dims=[16],
        ode_solver_method="rk4",
        use_cache=True,
    )
    cfg.update(overrides)
    return MIRAConfig(**cfg)


class TestTimeNormalization(unittest.TestCase):
    def test_unpadded_context_matches_pretraining_range(self):
        t = torch.tensor([[10.0, 12.5, 16.0, 22.0, 30.0]])
        t_min, unit_step = compute_time_norm_stats(t)
        norm = apply_time_normalization(t, t_min, unit_step, alpha=1.0, snap=None, enforce_monotonic=False)
        self.assertAlmostEqual(float(norm[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(norm[0, -1]), 4.0, places=5)

    def test_shift_scale_and_padding_invariance(self):
        raw = torch.tensor([[2.0, 3.0, 5.5, 9.0]])
        shifted_scaled = raw * 7.5 + 1000.0

        t_min1, step1 = compute_time_norm_stats(raw)
        t_min2, step2 = compute_time_norm_stats(shifted_scaled)
        n1 = apply_time_normalization(raw, t_min1, step1, alpha=1.0)
        n2 = apply_time_normalization(shifted_scaled, t_min2, step2, alpha=1.0)
        self.assertTrue(torch.allclose(n1, n2, atol=1e-4))

        padded = torch.tensor([[2.0, 3.0, 5.5, 9.0, 9999.0, -500.0]])
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
        t_min_p, step_p = compute_time_norm_stats(padded, attention_mask=mask)
        n_pad = apply_time_normalization(padded, t_min_p, step_p, alpha=1.0, attention_mask=mask)
        self.assertTrue(torch.allclose(n_pad[:, :4], n1, atol=1e-4))
        self.assertTrue(torch.all(n_pad[:, 4:] == 0.0))

    def test_single_token_decode_does_not_collapse(self):
        ctx = torch.tensor([[0.0, 2.0, 4.0, 6.0]])
        stats = compute_time_norm_stats(ctx)
        next_t = torch.tensor([[8.0]])
        norm_next, _, _ = normalize_time_for_ctrope(next_t, time_norm_stats=stats, enforce_monotonic=False)
        self.assertAlmostEqual(float(norm_next[0, 0]), 4.0, places=5)

    def test_vectorized_monotonic_matches_sequential_with_mask(self):
        times = torch.tensor([
            [0.0, 0.0, 0.0, 1.0, 0.5, 2.0, 0.0, 0.0],
            [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0],
        ])
        mask = torch.tensor([
            [1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ])
        eps = 1e-4
        out = enforce_unique_monotonic(times, eps=eps, attention_mask=mask)
        for b in range(times.shape[0]):
            valid = [float(out[b, i]) for i in range(times.shape[1]) if mask[b, i] == 1]
            for i in range(1, len(valid)):
                self.assertGreater(valid[i], valid[i - 1])
            for i in range(times.shape[1]):
                if mask[b, i] == 0:
                    self.assertEqual(float(out[b, i]), 0.0)

    def test_median_dt_scale_invariance_and_outlier_robustness(self):
        raw = torch.tensor([[0.0, 1.0, 2.0, 3.0, 1003.0, 1004.0, 1005.0]])
        _, span_step = compute_time_norm_stats(raw, scale_method="span")
        t_min_med, med_step = compute_time_norm_stats(raw, scale_method="median_dt")
        self.assertGreater(float(span_step[0, 0]), 100.0)
        self.assertAlmostEqual(float(med_step[0, 0]), 1.0, places=5)

        shifted_scaled = raw * 3.5 + 250.0
        t_min2, med_step2 = compute_time_norm_stats(shifted_scaled, scale_method="median_dt")
        n1 = apply_time_normalization(raw, t_min_med, med_step, snap=None, enforce_monotonic=False)
        n2 = apply_time_normalization(shifted_scaled, t_min2, med_step2, snap=None, enforce_monotonic=False)
        self.assertTrue(torch.allclose(n1, n2, atol=1e-4))

        padded = torch.cat([raw, torch.tensor([[9999.0, -50.0]])], dim=1)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0]])
        t_min_p, med_step_p = compute_time_norm_stats(padded, attention_mask=mask, scale_method="median_dt")
        self.assertAlmostEqual(float(med_step_p[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(t_min_p[0, 0]), 0.0, places=5)

        const_t = torch.tensor([[5.0, 5.0, 5.0]])
        _, const_step = compute_time_norm_stats(const_t, scale_method="median_dt")
        self.assertAlmostEqual(float(const_step[0, 0]), 1.0, places=5)

    def test_enforce_unique_monotonic_prev_last_time_matches_full(self):
        full = torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.5, 1.2, 1.0]])
        eps = 1e-4
        out_full = enforce_unique_monotonic(full, eps=eps)

        prefix = full[:, :4]
        suffix = full[:, 4:]
        out_prefix = enforce_unique_monotonic(prefix, eps=eps)
        out_suffix = enforce_unique_monotonic(suffix, eps=eps, prev_last_time=out_prefix[:, -1:])
        out_split = torch.cat([out_prefix, out_suffix], dim=1)
        self.assertTrue(torch.allclose(out_full, out_split, atol=1e-7))


class TestCoreModel(unittest.TestCase):
    def test_ctrope_no_sum_hash_collision(self):
        rope = ContinuousTimeRotaryEmbedding(dim=8)
        q = torch.ones(1, 2, 3, 8)
        k = torch.ones(1, 2, 3, 8)
        t1 = torch.tensor([[1.0, 2.0, 3.0]])
        t2 = torch.tensor([[0.0, 2.0, 4.0]])
        q1, _, _, _ = rope(q, k, t1)
        q2, _, _, _ = rope(q, k, t2)
        self.assertFalse(torch.allclose(q1, q2))

    def test_attention_respects_time_aware_rotary_flag(self):
        cfg_std = _tiny_config(time_aware_rotary=False, use_terminal_ode=False)
        model_std = MIRAModel(cfg_std)
        self.assertIsInstance(model_std.layers[0].self_attn.rotary_emb, MIRARotaryEmbedding)

        cfg_ct = _tiny_config(time_aware_rotary=True, use_terminal_ode=False)
        model_ct = MIRAModel(cfg_ct)
        self.assertIsInstance(model_ct.layers[0].self_attn.rotary_emb, ContinuousTimeRotaryEmbedding)

    def test_flash_attn_fallback_for_ctrope(self):
        cfg = _tiny_config(time_aware_rotary=True, use_terminal_ode=False)
        cfg._attn_implementation = "flash_attention_2"
        model = MIRAModel(cfg)
        self.assertEqual(model._attn_implementation, "eager")
        self.assertEqual(type(model.layers[0].self_attn).__name__, "MIRAAttention")

    def test_load_balancing_loss_respects_top_k_and_zero_mask(self):
        logits = (torch.randn(2 * 5, 4),)
        loss_k1 = load_balancing_loss_func(logits, num_experts=4, top_k=1)
        loss_k3 = load_balancing_loss_func(logits, num_experts=4, top_k=3)
        self.assertTrue(torch.isfinite(loss_k1))
        self.assertTrue(torch.isfinite(loss_k3))

        zero_mask = torch.zeros(2, 5, dtype=torch.long)
        loss_zero = load_balancing_loss_func(logits, num_experts=4, top_k=2, attention_mask=zero_mask)
        self.assertTrue(torch.isfinite(loss_zero))

        cfg_dense = _tiny_config(use_dense=True, apply_aux_loss=True, use_terminal_ode=False)
        dense_model = MIRAForPrediction(cfg_dense)
        out = dense_model(
            input_ids=torch.randn(2, 5, 1),
            time_values=torch.linspace(0, 4, 5).unsqueeze(0).expand(2, -1),
            labels=torch.randn(2, 5),
            return_dict=True,
        )
        self.assertTrue(torch.isfinite(out.loss))

    def test_kv_cache_matches_full_rollout_and_causality(self):
        torch.manual_seed(0)
        cfg = _tiny_config()
        model = MIRAForPrediction(cfg)
        model.eval()

        C, P = 10, 5
        values = torch.sin(torch.linspace(0, 3, C + P)).unsqueeze(0)
        times = torch.cumsum(torch.tensor([[0.0, 0.5, 1.2, 0.8, 1.5, 0.7, 1.1, 0.9, 1.3, 1.0, 0.6, 1.4, 0.9, 1.1, 1.8]]), dim=1)

        pred_cache = mira_predict_autoregressive_norm(
            model, values, times, C, P, use_cache=True, use_ode=cfg.use_terminal_ode
        )
        pred_full = mira_predict_autoregressive_norm(
            model, values, times, C, P, use_cache=False, use_ode=cfg.use_terminal_ode
        )
        self.assertEqual(pred_cache.shape, (P,))
        self.assertTrue(torch.allclose(pred_cache, pred_full, atol=1e-4, rtol=1e-4))

        values_mod = values.clone()
        values_mod[:, C:] = 999.0
        times_mod = times.clone()
        times_mod[:, C + 1:] = times_mod[:, C + 1:] + 500.0
        pred_mod = mira_predict_autoregressive_norm(
            model, values_mod, times_mod, C, P, use_cache=True, use_ode=cfg.use_terminal_ode
        )
        self.assertAlmostEqual(float(pred_cache[0]), float(pred_mod[0]), places=5)

    def test_right_padded_training_matches_unpadded(self):
        torch.manual_seed(42)
        cfg = _tiny_config()
        model = MIRAForPrediction(cfg)
        model.eval()

        x = torch.randn(1, 6, 1)
        t = torch.tensor([[0.0, 1.0, 2.5, 4.0, 5.5, 7.0]])
        next_t = torch.tensor([8.5])
        y = torch.tensor([[0.25]])
        lm = torch.ones(1, 1)

        out_clean = model(
            input_ids=x,
            time_values=t,
            next_target_time_values=next_t,
            attention_mask=torch.ones(1, 6, dtype=torch.long),
            labels=y,
            loss_masks=lm,
            return_dict=True,
        )

        x_pad = torch.cat([x, torch.zeros(1, 3, 1)], dim=1)
        t_pad = torch.cat([t, torch.full((1, 3), 7.0)], dim=1)
        mask_pad = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)

        out_pad = model(
            input_ids=x_pad,
            time_values=t_pad,
            next_target_time_values=next_t,
            attention_mask=mask_pad,
            labels=y,
            loss_masks=lm,
            return_dict=True,
        )
        self.assertTrue(torch.allclose(out_clean.logits, out_pad.logits, atol=1e-4))
        self.assertTrue(torch.allclose(out_clean.loss, out_pad.loss, atol=1e-4))

    def test_generate_with_irregular_future_times_and_cache(self):
        torch.manual_seed(7)
        cfg = _tiny_config()
        model = MIRAForPrediction(cfg)
        model.eval()

        x = torch.randn(2, 8)
        t = torch.linspace(10.0, 24.0, 8).unsqueeze(0).expand(2, -1)
        fut_t = torch.tensor([[25.5, 28.0, 29.2, 33.0]]).expand(2, -1)

        out_cached = model.generate(
            inputs=x,
            time_values=t,
            future_time_values=fut_t,
            max_new_tokens=4,
            use_cache=True,
        )
        out_uncached = model.generate(
            inputs=x,
            time_values=t,
            future_time_values=fut_t,
            max_new_tokens=4,
            use_cache=False,
        )
        self.assertEqual(out_cached.shape, (2, 12))
        self.assertTrue(torch.allclose(out_cached, out_uncached, atol=1e-4, rtol=1e-4))

    def test_constant_context_window_safe_std(self):
        ctx = torch.full((2, 12), 5.0)
        mean, std = compute_context_value_stats(ctx)
        self.assertTrue(torch.allclose(mean, torch.full((2, 1), 5.0)))
        self.assertTrue(torch.allclose(std, torch.ones((2, 1))))

    def test_ode_under_bfloat16_weights(self):
        if not is_torchdiffeq_available:
            self.skipTest("torchdiffeq not installed")
        torch.manual_seed(3)
        cfg = _tiny_config(use_terminal_ode=True)
        model = MIRAForPrediction(cfg).to(torch.bfloat16)
        model.eval()
        x = torch.randn(2, 6, 1, dtype=torch.bfloat16)
        t = torch.linspace(0.0, 5.0, 6).unsqueeze(0).expand(2, -1)
        next_t = torch.tensor([6.5, 7.0])
        out = model(input_ids=x, time_values=t, next_target_time_values=next_t, return_dict=True)
        self.assertEqual(out.logits.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out.logits).all())


class TestDatasetsAndCollator(unittest.TestCase):
    def test_jsonl_window_and_collator_end_to_end(self):
        rows = [
            {"sequence": [1.0, 2.0, 3.0, 4.0, 5.0], "time": [0.0, 1.0, 2.0, 3.0, 4.0], "mask": [1, 1, 1, 1, 1]},
            {
                "sequence": [10.0, 12.0, 0.0, 16.0, 18.0, 22.0, 26.0],
                "time": [0.0, 1.0, 1.5, 3.0, 4.0, 6.0, 9.0],
                "mask": [1, 1, 0, 1, 1, 1, 1],
                "is_valid": True,
                "note": None,
            },
            {
                "sequence": [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0],
                "time": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                "mask": [1, 1, 1, 1, 1, 1, 1],
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "sample.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

            ds = TimeAwareJSONLDataset(path)
            self.assertIsNone(ds.data_normalizer)
            self.assertEqual(ds.get_sequence_length_by_idx(0), 5)
            self.assertEqual(ds.get_sequence_length_by_idx(1), 7)

            wds = TimeAwareWindowDataset(
                dataset=ds,
                context_length=5,
                min_valid_history=1,
                normalization_method="zero",
            )
            samples = [wds[i] for i in range(len(wds))]
            self.assertGreater(len(samples), 0)
            self.assertTrue(all(s is not None for s in samples))

            for s in samples:
                self.assertAlmostEqual(float(s["input_ids"].mean()), 0.0, places=4)
                self.assertAlmostEqual(float(s["input_ids"].std()), 1.0, places=4)

            batch = time_aware_collate_fn(samples)
            self.assertIn("loss_masks", batch)
            self.assertIn("next_target_time_values", batch)
            self.assertEqual(batch["labels"].shape, (len(samples), 1))
            self.assertEqual(batch["loss_masks"].shape, (len(samples), 1))
            self.assertEqual(batch["next_target_time_values"].shape, (len(samples),))

            mira_ds = MIRADataset(path, normalization_method="zero")
            mira_wds = MIRAWindowDataset(mira_ds, context_length=4)
            w0 = mira_wds[0]
            self.assertEqual(len(w0["input_ids"]), 4)
            self.assertEqual(len(w0["time_values"]), 4)

            eval_ds = GeneralEvalDataset(path, context_length=4, prediction_length=2, onfly_norm=True)
            item = eval_ds[0]
            self.assertAlmostEqual(float(item["inputs"].mean()), 0.0, places=4)
            self.assertAlmostEqual(float(item["inputs"].std()), 1.0, places=4)

    def test_dense_ode_and_multi_jump_dataset_and_collator(self):
        rows = [
            {
                "sequence": [10.0, 12.0, 15.0, 19.0, 24.0, 30.0, 37.0, 45.0],
                "time": [0.0, 1.0, 2.5, 4.0, 6.0, 8.5, 11.0, 14.0],
                "mask": [1, 1, 1, 1, 1, 1, 1, 1],
            },
            {
                "sequence": [1.0, 2.0, 99.0, 4.0, 5.0, 99.0, 7.0, 8.0],
                "time": [0.0, 0.5, 1.0, 2.0, 3.5, 4.0, 6.0, 9.0],
                "mask": [1, 1, 0, 1, 1, 0, 1, 1],
            },
        ]
        np.random.seed(123)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "dense.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

            ds = TimeAwareJSONLDataset(path)
            wds = TimeAwareWindowDataset(
                dataset=ds,
                context_length=7,
                min_valid_history=2,
                normalization_method="zero",
                dense_ode_supervision=True,
                ode_num_jump_targets=3,
                ode_max_jump_steps=4,
            )
            samples = [wds[i] for i in range(len(wds))]
            self.assertEqual(len(samples), 2)

            for s in samples:
                L = len(s["input_ids"])
                self.assertEqual(len(s["labels"]), L)
                self.assertEqual(len(s["next_target_time_values"]), L)
                self.assertEqual(len(s["loss_masks"]), L)
                self.assertEqual(int(s["loss_masks"][0]), 0)
                self.assertTrue(np.all(s["loss_masks"][1:] == 1))
                self.assertTrue(np.allclose(s["labels"][:-1], s["input_ids"][1:]))
                self.assertTrue(np.allclose(s["next_target_time_values"][:-1], s["time_values"][1:]))
                self.assertEqual(len(s["jump_anchor_indices"]), 3)
                for k in range(3):
                    if s["jump_loss_masks"][k] > 0:
                        a = int(s["jump_anchor_indices"][k])
                        self.assertGreaterEqual(a, 1)
                        self.assertLess(a, L - 1)
                        self.assertGreater(float(s["jump_target_time_values"][k]), float(s["time_values"][a]))

            batch = time_aware_collate_fn(samples)
            max_len = batch["input_ids"].shape[1]
            self.assertEqual(batch["next_target_time_values"].shape, (2, max_len))
            self.assertEqual(batch["labels"].shape, (2, max_len))
            self.assertEqual(batch["jump_anchor_indices"].shape, (2, 3))
            self.assertEqual(batch["jump_target_time_values"].shape, (2, 3))
            self.assertEqual(batch["jump_labels"].shape, (2, 3))
            self.assertEqual(batch["jump_loss_masks"].shape, (2, 3))
            padded_mask = batch["attention_mask"] == 0
            if padded_mask.any():
                self.assertTrue(
                    torch.allclose(batch["next_target_time_values"][padded_mask], batch["time_values"][padded_mask])
                )

    def test_irregularity_augmentations_preserve_invariants(self):
        rows = [
            {
                "sequence": list(np.linspace(1.0, 20.0, 20)),
                "time": list(np.linspace(0.0, 19.0, 20)),
                "mask": [1] * 20,
            }
        ]
        np.random.seed(7)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "aug.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

            ds = TimeAwareJSONLDataset(path)
            wds = TimeAwareWindowDataset(
                dataset=ds,
                context_length=19,
                min_valid_history=5,
                normalization_method="zero",
                aug_drop_prob=0.5,
                aug_block_mask_prob=1.0,
                aug_block_max_ratio=0.3,
                aug_time_scale_jitter=0.5,
            )
            for _ in range(10):
                s = wds[0]
                self.assertGreaterEqual(len(s["input_ids"]), 5)
                all_t = np.concatenate([s["time_values"], [float(s["next_target_time_values"])]])
                self.assertTrue(np.all(np.diff(all_t) > 0))

    def test_allow_short_sequences_uses_whole_series_as_one_window(self):
        rows = [
            {"sequence": [1.0, 2.0, 4.0, 3.0, 5.0], "time": [0.0, 0.7, 1.1, 3.0, 3.4]},
            {"sequence": list(np.arange(12.0)), "time": list(np.arange(12.0))},
            {"sequence": [7.0], "time": [0.0]},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "short.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            ds = TimeAwareJSONLDataset(path)

            legacy = TimeAwareWindowDataset(dataset=ds, context_length=8, dense_ode_supervision=True)
            self.assertEqual(sorted({int(s) for s, _ in legacy.valid_windows}), [1])

            wds = TimeAwareWindowDataset(
                dataset=ds, context_length=8, dense_ode_supervision=True,
                ode_num_jump_targets=2, ode_max_jump_steps=3, allow_short_sequences=True,
            )
            windows = [(int(s), int(o)) for s, o in wds.valid_windows]
            self.assertEqual(windows.count((0, 0)), 1)
            self.assertEqual(len([w for w in windows if w[0] == 1]), len(legacy.valid_windows))
            self.assertFalse(any(w[0] == 2 for w in windows))

            short = wds[windows.index((0, 0))]
            self.assertEqual(len(short["input_ids"]), 4)
            np.testing.assert_allclose(short["time_values"], [0.0, 0.7, 1.1, 3.0], rtol=1e-6)
            np.testing.assert_allclose(short["next_target_time_values"], [0.7, 1.1, 3.0, 3.4], rtol=1e-6)
            self.assertEqual(len(short["labels"]), 4)

            batch = time_aware_collate_fn([short, wds[windows.index((1, 0))]])
            self.assertEqual(tuple(batch["input_ids"].shape), (2, 8))
            self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 1, 0, 0, 0, 0])
            self.assertEqual(batch["loss_masks"][0].tolist(), [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

            torch.manual_seed(5)
            model = MIRAForPrediction(_tiny_config(use_terminal_ode=True, ode_solver_method="rk4"))
            out = model(**batch, return_dict=True)
            self.assertTrue(torch.isfinite(out.loss))


class TestUpgradedMIRA(unittest.TestCase):
    def test_step0_checkpoint_equivalence_and_step1_gradients(self):
        torch.manual_seed(11)
        legacy_cfg = _tiny_config(
            use_terminal_ode=True,
            ode_func_type="mlp",
            ode_solver_method="rk4",
            ode_num_steps=4,
            loss_type="huber",
        )
        legacy_model = MIRAForPrediction(legacy_cfg)
        legacy_model.eval()

        x = torch.randn(2, 8, 1)
        t = torch.cumsum(torch.tensor([[0.0, 0.5, 1.3, 0.7, 2.0, 0.9, 1.1, 1.4]]), dim=1).expand(2, -1)
        next_t = torch.tensor([10.0, 11.5])
        y = torch.randn(2, 1)

        with torch.no_grad():
            out_old = legacy_model(
                input_ids=x,
                time_values=t,
                next_target_time_values=next_t,
                return_dict=True,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_model.save_pretrained(tmpdir)

            for loss_type in ("quantile", "gaussian_nll"):
                upgraded_cfg = MIRAConfig.from_pretrained(tmpdir)
                upgraded_cfg.use_input_time_features = True
                upgraded_cfg.use_input_velocity_feature = True
                upgraded_cfg.use_time_conditioned_router = True
                upgraded_cfg.learnable_ctrope_freq = True
                upgraded_cfg.use_time_decay_bias = True
                upgraded_cfg.ode_func_type = "hybrid_film"
                upgraded_cfg.ode_solver_method = "rk4"
                upgraded_cfg.ode_num_steps = 4
                upgraded_cfg.loss_type = loss_type
                upgraded_cfg.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

                upgraded_model = MIRAForPrediction.from_pretrained(tmpdir, config=upgraded_cfg)
                upgraded_model.eval()

                with torch.no_grad():
                    out_new = upgraded_model(
                        input_ids=x,
                        time_values=t,
                        next_target_time_values=next_t,
                        return_dict=True,
                    )

                self.assertTrue(
                    torch.allclose(out_old.logits, out_new.logits, atol=1e-5),
                    f"Step-0 logits diverged for loss_type={loss_type}: max diff={(out_old.logits - out_new.logits).abs().max()}",
                )

                if loss_type == "quantile":
                    self.assertIsNotNone(out_new.quantile_predictions)
                    q = out_new.quantile_predictions
                    self.assertTrue(torch.all(q[..., 1:] >= q[..., :-1] - 1e-6))
                    self.assertTrue(torch.allclose(q[..., 2], out_new.logits, atol=1e-5))
                else:
                    self.assertIsNotNone(out_new.scale_predictions)
                    self.assertTrue(
                        torch.allclose(out_new.scale_predictions, torch.ones_like(out_new.scale_predictions), atol=1e-4)
                    )

                upgraded_model.train()
                out_train = upgraded_model(
                    input_ids=x,
                    time_values=t,
                    next_target_time_values=next_t,
                    labels=y,
                    return_dict=True,
                )
                self.assertTrue(torch.isfinite(out_train.loss))
                out_train.loss.backward()

                key_markers = [
                    "time_film_proj.weight",
                    "time_router_proj.weight",
                    "log_freq_scale",
                    "time_decay_gate",
                    "residual_ode.out_proj.weight",
                ]
                key_markers.append("quantile_spread_heads" if loss_type == "quantile" else "scale_heads")
                for marker in key_markers:
                    matched = [
                        p for n, p in upgraded_model.named_parameters() if marker in n and p.grad is not None
                    ]
                    self.assertTrue(len(matched) > 0, f"No gradient found for {marker}")
                    self.assertTrue(
                        any(p.grad.abs().max().item() > 0.0 for p in matched),
                        f"Zero gradient for {marker} under loss_type={loss_type}",
                    )

    def test_gated_film_ode_identity_and_builtin_solvers(self):
        for solver in ("rk4", "heun"):
            torch.manual_seed(5)
            cfg = _tiny_config(
                use_terminal_ode=True,
                ode_func_type="gated_film",
                ode_solver_method=solver,
                ode_num_steps=4,
            )
            model = MIRAForPrediction(cfg)
            model.eval()
            h_in = torch.randn(4, cfg.hidden_size)
            t0 = torch.zeros(4)
            t1 = torch.tensor([0.5, 1.5, 3.0, 5.0])
            with torch.no_grad():
                h_out = model.ode_extrapolation_block(h_N=h_in, t_N=t0, t_Nplus1=t1)
            self.assertTrue(torch.allclose(h_in, h_out, atol=1e-5))

            model_bf16 = model.to(torch.bfloat16)
            model_bf16.train()
            x = torch.randn(2, 6, 1, dtype=torch.bfloat16)
            t = torch.linspace(0.0, 5.0, 6).unsqueeze(0).expand(2, -1)
            next_t = torch.tensor([6.5, 7.5])
            y = torch.randn(2, 1, dtype=torch.bfloat16)
            out = model_bf16(input_ids=x, time_values=t, next_target_time_values=next_t, labels=y, return_dict=True)
            self.assertEqual(out.logits.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()

    def test_kv_cache_equivalence_with_all_part_a_and_part_b_upgrades(self):
        torch.manual_seed(21)
        cfg = _tiny_config(
            time_scale_method="median_dt",
            time_snap=None,
            use_input_time_features=True,
            use_input_velocity_feature=True,
            use_time_conditioned_router=True,
            learnable_ctrope_freq=True,
            use_time_decay_bias=True,
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            ode_num_steps=4,
            loss_type="quantile",
        )
        model = MIRAForPrediction(cfg)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if MIRAForPrediction.is_new_module_param(name):
                    param.add_(torch.randn_like(param) * 0.1)
        model.eval()

        C, P = 10, 5
        values = torch.sin(torch.linspace(0, 4, C + P)).unsqueeze(0)
        times = torch.cumsum(
            torch.tensor([[0.0, 0.4, 1.7, 0.6, 2.3, 0.8, 1.1, 0.5, 1.9, 1.0, 0.7, 1.5, 0.9, 2.1, 1.2]]),
            dim=1,
        )

        pred_cache = mira_predict_autoregressive_norm(model, values, times, C, P, use_cache=True, use_ode=True)
        pred_full = mira_predict_autoregressive_norm(model, values, times, C, P, use_cache=False, use_ode=True)
        self.assertTrue(
            torch.allclose(pred_cache, pred_full, atol=1e-4, rtol=1e-4),
            f"mira_inference cache mismatch: max diff={(pred_cache - pred_full).abs().max()}",
        )

        x_gen = values[:, :C].expand(2, -1)
        t_gen = times[:, :C].expand(2, -1)
        fut_gen = times[:, C:].expand(2, -1)
        out_cached = model.generate(
            inputs=x_gen, time_values=t_gen, future_time_values=fut_gen, max_new_tokens=P, use_cache=True
        )
        out_uncached = model.generate(
            inputs=x_gen, time_values=t_gen, future_time_values=fut_gen, max_new_tokens=P, use_cache=False
        )
        self.assertTrue(
            torch.allclose(out_cached, out_uncached, atol=1e-4, rtol=1e-4),
            f"generate cache mismatch: max diff={(out_cached - out_uncached).abs().max()}",
        )

        cfg_decay = _tiny_config(time_aware_rotary=False, use_time_decay_bias=True, use_terminal_ode=False)
        cfg_decay._attn_implementation = "flash_attention_2"
        model_decay = MIRAModel(cfg_decay)
        self.assertEqual(model_decay._attn_implementation, "eager")

    def test_dense_and_multi_jump_ode_supervision_causality_and_bf16(self):
        torch.manual_seed(33)
        cfg = _tiny_config(
            use_input_time_features=True,
            use_time_decay_bias=True,
            use_terminal_ode=True,
            ode_func_type="gated_film",
            ode_solver_method="rk4",
            ode_num_steps=3,
            ode_jump_loss_weight=0.5,
            loss_type="gaussian_nll",
        )
        model = MIRAForPrediction(cfg)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if MIRAForPrediction.is_new_module_param(name):
                    param.add_(torch.randn_like(param) * 0.05)

        B, L, K = 2, 7, 3
        x = torch.randn(B, L, 1)
        t = torch.cumsum(torch.rand(B, L) + 0.2, dim=1)
        next_t = torch.cat([t[:, 1:], t[:, -1:] + 1.0], dim=1)
        labels = torch.randn(B, L)
        attn_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
        loss_masks = torch.tensor([[0, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 0, 0]], dtype=torch.float32)

        jump_anchors = torch.tensor([[1, 2, 3], [0, 1, 0]], dtype=torch.long)
        jump_t = torch.tensor([[t[0, 4], t[0, 5], next_t[0, 6]], [t[1, 3], t[1, 4], t[1, 4]]], dtype=torch.float32)
        jump_y = torch.randn(B, K)
        jump_m = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float32)

        model.eval()
        fixed_stats = compute_time_norm_stats(t, attention_mask=attn_mask)
        with torch.no_grad():
            out1 = model(
                input_ids=x,
                time_values=t,
                next_target_time_values=next_t,
                attention_mask=attn_mask,
                time_norm_stats=fixed_stats,
                return_dict=True,
            )
            x_pert = x.clone()
            t_pert = t.clone()
            next_t_pert = next_t.clone()
            x_pert[:, 4:] = 100.0
            t_pert[:, 4:] = t_pert[:, 4:] + 50.0
            next_t_pert[:, 4:] = next_t_pert[:, 4:] + 50.0
            out2 = model(
                input_ids=x_pert,
                time_values=t_pert,
                next_target_time_values=next_t_pert,
                attention_mask=attn_mask,
                time_norm_stats=fixed_stats,
                return_dict=True,
            )
        self.assertTrue(torch.allclose(out1.logits[:, :3], out2.logits[:, :3], atol=1e-5))

        for dtype in (torch.float32, torch.bfloat16):
            m_run = MIRAForPrediction(cfg).to(dtype=dtype)
            m_run.train()
            out = m_run(
                input_ids=x.to(dtype),
                time_values=t,
                next_target_time_values=next_t,
                attention_mask=attn_mask,
                labels=labels.to(dtype),
                loss_masks=loss_masks,
                jump_anchor_indices=jump_anchors,
                jump_target_time_values=jump_t,
                jump_labels=jump_y.to(dtype),
                jump_loss_masks=jump_m,
                return_dict=True,
            )
            self.assertEqual(out.logits.shape, (B, L, 1))
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()

    def test_trainer_differential_lr_and_freeze_backbone(self):
        cfg = _tiny_config(
            use_input_time_features=True,
            use_time_decay_bias=True,
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            loss_type="quantile",
        )
        model = MIRAForPrediction(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            args = MIRATrainingArguments(
                output_dir=tmpdir,
                learning_rate=1e-4,
                min_learning_rate=1e-5,
                lr_scheduler_type="cosine",
                new_module_lr_multiplier=5.0,
                weight_decay=0.1,
                max_steps=10,
                report_to=[],
            )
            trainer = MIRATrainer(model=model, args=args)
            opt = trainer.create_optimizer()
            lrs = sorted({round(g["lr"], 8) for g in opt.param_groups})
            self.assertEqual(lrs, [round(1e-4, 8), round(5e-4, 8)])

            sched = trainer.create_scheduler(num_training_steps=10, optimizer=opt)
            opt.step()
            sched.step()
            stepped_lrs = sorted({g["lr"] for g in opt.param_groups})
            self.assertAlmostEqual(stepped_lrs[-1] / stepped_lrs[0], 5.0, places=4)

            for name, p in model.named_parameters():
                p.requires_grad = model.is_new_module_param(name)
            trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
            frozen_names = [n for n, p in model.named_parameters() if not p.requires_grad]
            self.assertTrue(len(trainable_names) > 0 and len(frozen_names) > 0)
            self.assertTrue(all(model.is_new_module_param(n) for n in trainable_names))
            self.assertTrue(all(not model.is_new_module_param(n) for n in frozen_names))

    def test_loop_layer_range_resolution_and_validation(self):
        self.assertEqual(_tiny_config(num_hidden_layers=12, num_loop_steps=3).get_loop_layer_range(), (4, 8))
        self.assertEqual(_tiny_config(num_hidden_layers=6, num_loop_steps=3).get_loop_layer_range(), (2, 4))
        self.assertEqual(_tiny_config(num_hidden_layers=3, num_loop_steps=2).get_loop_layer_range(), (1, 2))
        self.assertEqual(_tiny_config(num_hidden_layers=2, num_loop_steps=2).get_loop_layer_range(), (0, 2))
        self.assertEqual(
            _tiny_config(num_hidden_layers=6, num_loop_steps=2, loop_start_layer=1, loop_end_layer=5).get_loop_layer_range(),
            (1, 5),
        )
        with self.assertRaises(ValueError):
            _tiny_config(num_hidden_layers=6, num_loop_steps=0)
        with self.assertRaises(ValueError):
            _tiny_config(num_hidden_layers=6, num_loop_steps=2, loop_start_layer=4, loop_end_layer=4)
        with self.assertRaises(ValueError):
            _tiny_config(num_hidden_layers=6, num_loop_steps=2, loop_start_layer=0, loop_end_layer=7)

    def test_middle_loop_checkpoint_step0_equivalence_and_gradients(self):
        torch.manual_seed(2026)
        legacy_cfg = _tiny_config(
            num_hidden_layers=6,
            use_terminal_ode=True,
            ode_func_type="mlp",
            ode_solver_method="rk4",
            ode_num_steps=2,
            num_loop_steps=1,
        )
        legacy_model = MIRAForPrediction(legacy_cfg)
        legacy_model.eval()

        x = torch.randn(2, 8, 1)
        t = torch.cumsum(torch.rand(2, 8) + 0.25, dim=1)
        t_next = t[:, -1:] + 0.75

        with torch.no_grad():
            legacy_out = legacy_model(
                input_ids=x,
                time_values=t,
                next_target_time_values=t_next,
                return_dict=True,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_model.save_pretrained(tmpdir)
            loop_cfg = MIRAConfig.from_pretrained(tmpdir)
            loop_cfg.num_loop_steps = 3
            loop_cfg.loop_input_injection = True
            loop_cfg.loop_use_router_embed = True

            loop_model = MIRAForPrediction.from_pretrained(tmpdir, config=loop_cfg)
            loop_model.eval()

            for idx, layer in enumerate(loop_model.model.layers):
                has_bias = layer.ffn_layer.loop_router_bias is not None
                self.assertEqual(has_bias, 2 <= idx < 4)

            loop_param_names = [
                n for n, _ in loop_model.named_parameters()
                if "loop_controller" in n or "loop_router_bias" in n
            ]
            self.assertGreater(len(loop_param_names), 0)
            self.assertTrue(all(loop_model.is_new_module_param(n) for n in loop_param_names))

            with torch.no_grad():
                loop_out = loop_model(
                    input_ids=x,
                    time_values=t,
                    next_target_time_values=t_next,
                    return_dict=True,
                )
            self.assertTrue(
                torch.allclose(legacy_out.logits, loop_out.logits, atol=1e-5),
                f"Step-0 max diff={(legacy_out.logits - loop_out.logits).abs().max().item()}",
            )

            loop_model.train()
            y = torch.randn(2, 1, 1)
            out1 = loop_model(
                input_ids=x,
                time_values=t,
                next_target_time_values=t_next,
                labels=y,
                return_dict=True,
            )
            out1.loss.backward()
            self.assertIsNotNone(loop_model.model.loop_controller.loop_out_gate.grad)
            self.assertGreater(loop_model.model.loop_controller.loop_out_gate.grad.abs().max().item(), 0.0)
            self.assertIsNotNone(loop_model.model.loop_controller.loop_in_gate.grad)
            self.assertIsNotNone(loop_model.model.loop_controller.loop_step_embed.grad)
            self.assertIsNotNone(loop_model.model.loop_controller.loop_in_norm.weight.grad)

            with torch.no_grad():
                loop_model.model.loop_controller.loop_out_gate.add_(0.15)
            loop_model.zero_grad()
            out2 = loop_model(
                input_ids=x,
                time_values=t,
                next_target_time_values=t_next,
                labels=y,
                return_dict=True,
            )
            out2.loss.backward()
            self.assertGreater(loop_model.model.loop_controller.loop_in_gate.grad.abs().max().item(), 0.0)
            self.assertGreater(loop_model.model.loop_controller.loop_step_embed.grad.abs().max().item(), 0.0)
            self.assertGreater(loop_model.model.loop_controller.loop_in_norm.weight.grad.abs().max().item(), 0.0)
            for idx in (2, 3):
                rb_grad = loop_model.model.layers[idx].ffn_layer.loop_router_bias.grad
                self.assertIsNotNone(rb_grad)
                self.assertGreater(rb_grad.abs().max().item(), 0.0)

    def test_middle_loop_kv_cache_equivalence_test_time_scaling_and_grad_ckpt(self):
        torch.manual_seed(2027)
        cfg = _tiny_config(
            num_hidden_layers=6,
            use_input_time_features=True,
            use_input_velocity_feature=True,
            use_time_conditioned_router=True,
            learnable_ctrope_freq=True,
            use_time_decay_bias=True,
            time_scale_method="median_dt",
            time_snap=None,
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            num_loop_steps=3,
            loop_input_injection=True,
            loop_use_router_embed=True,
        )
        model = MIRAForPrediction(cfg)
        with torch.no_grad():
            model.model.loop_controller.loop_out_gate.normal_(0.0, 0.25)
            model.model.loop_controller.loop_in_gate.normal_(0.5, 0.2)
            model.model.loop_controller.loop_step_embed.normal_(0.0, 0.1)
            for idx in (2, 3):
                model.model.layers[idx].ffn_layer.loop_router_bias.normal_(0.0, 0.2)
            model.model.embed_layer.time_film_proj.weight.normal_(0.0, 0.05)
            for layer in model.model.layers:
                layer.self_attn.time_decay_gate.fill_(0.25)

        model.eval()
        values = torch.randn(2, 12)
        times = torch.cumsum(torch.rand(2, 12) + 0.3, dim=1)

        for k_steps in (3, 4, 1):
            p_cached = mira_predict_autoregressive_norm(
                model, values, times, context_len=7, pred_len=5, use_cache=True, use_ode=True, num_loop_steps=k_steps
            )
            p_uncached = mira_predict_autoregressive_norm(
                model, values, times, context_len=7, pred_len=5, use_cache=False, use_ode=True, num_loop_steps=k_steps
            )
            self.assertTrue(
                torch.allclose(p_cached, p_uncached, atol=1e-4),
                f"Looped (K={k_steps}) KV-cache mismatch max diff={(p_cached - p_uncached).abs().max().item()}",
            )

        gen_cached = model.generate(
            inputs=values[:, :7],
            time_values=times[:, :7],
            future_time_values=times[:, 7:11],
            max_new_tokens=4,
            use_cache=True,
        )
        gen_uncached = model.generate(
            inputs=values[:, :7],
            time_values=times[:, :7],
            future_time_values=times[:, 7:11],
            max_new_tokens=4,
            use_cache=False,
        )
        self.assertTrue(
            torch.allclose(gen_cached, gen_uncached, atol=1e-4),
            f"Looped generate() KV-cache mismatch max diff={(gen_cached - gen_uncached).abs().max().item()}",
        )

        model.gradient_checkpointing_enable()
        model.train()
        out = model(
            input_ids=values[:, :8].unsqueeze(-1),
            time_values=times[:, :8],
            next_target_time_values=times[:, 8:9],
            labels=values[:, 8:9].unsqueeze(-1),
            return_dict=True,
        )
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()


    def test_dense_target_dt_trajectory_ode_and_block_rollout(self):
        torch.manual_seed(7)
        cfg = _tiny_config(
            use_input_time_features=True,
            use_input_velocity_feature=True,
            use_additive_time_token=True,
            use_target_dt_conditioning=True,
            use_time_conditioned_router=True,
            learnable_ctrope_freq=True,
            use_time_decay_bias=True,
            time_scale_method="median_dt",
            time_snap=None,
            use_terminal_ode=True,
            ode_func_type="gated_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            ode_traj_horizon=4,
            ode_traj_substeps=1,
            ode_anchor_residual=True,
            num_loop_steps=2,
        )
        model = MIRAForPrediction(cfg)
        with torch.no_grad():
            model.ode_extrapolation_block.ode_func.out_proj.weight.normal_(0.0, 0.05)
            model.ode_extrapolation_block.ode_func.anchor_proj.weight.normal_(0.0, 0.05)
            model.model.target_dt_proj.weight.normal_(0.0, 0.05)
            model.model.loop_controller.loop_out_gate.normal_(0.0, 0.2)

        h_n = torch.randn(3, cfg.hidden_size)
        t_n = torch.tensor([1.0, 2.5, 0.0])
        t_next = torch.tensor([2.0, 3.3, 0.8])
        out_single = model.ode_extrapolation_block(h_n, t_n, t_next)
        out_traj1 = model.ode_extrapolation_block.forward_trajectory(
            h_n, t_n, t_next.unsqueeze(1), substeps=cfg.ode_num_steps
        )[:, 0, :]
        self.assertTrue(
            torch.allclose(out_single, out_traj1, atol=1e-5),
            f"Trajectory H=1 mismatch max={(out_single - out_traj1).abs().max().item()}",
        )

        with tempfile.TemporaryDirectory() as tmp:
            jpath = os.path.join(tmp, "traj.jsonl")
            with open(jpath, "w") as f:
                for i in range(2):
                    seq = np.sin(np.linspace(0.0, 4.0, 20) + i).tolist()
                    tm = np.cumsum(np.full(20, 1.0) + 0.1 * i).tolist()
                    f.write(json.dumps({"sequence": seq, "time": tm}) + "\n")
            base = TimeAwareJSONLDataset(jpath)
            ds = TimeAwareWindowDataset(
                base,
                context_length=14,
                normalization_method="zero",
                dense_ode_supervision=True,
                ode_traj_anchors=3,
                ode_traj_horizon=4,
                allow_short_sequences=True,
            )
            batch = time_aware_collate_fn([ds[0], ds[1]])

        model.train()
        out = model(**batch, return_dict=True)
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()
        self.assertIsNotNone(model.ode_extrapolation_block.ode_func.anchor_proj.weight.grad)
        self.assertIsNotNone(model.model.target_dt_proj.weight.grad)

        model.eval()
        values = torch.randn(2, 16)
        times = torch.cumsum(torch.rand(2, 16) + 0.4, dim=1)
        p_cached = mira_predict_autoregressive_norm(
            model, values, times, context_len=8, pred_len=8, use_cache=True, use_ode=True, ode_block_size=4
        )
        p_uncached = mira_predict_autoregressive_norm(
            model, values, times, context_len=8, pred_len=8, use_cache=False, use_ode=True, ode_block_size=4
        )
        self.assertEqual(p_cached.shape, (2, 8))
        self.assertTrue(
            torch.allclose(p_cached, p_uncached, atol=1e-4),
            f"Block-ODE KV-cache mismatch max={(p_cached - p_uncached).abs().max().item()}",
        )


    def test_round2_local_timescale_and_dt_compress(self):
        from MIRA.models.modeling_mira import _compress_ode_dt
        dt = torch.tensor([0.0, 1.0, 2.5, 5.0, 10.0])
        comp = _compress_ode_dt(dt, threshold=2.5)
        self.assertTrue(torch.allclose(comp[:3], dt[:3], atol=1e-6))
        expected_tail = 2.5 + 2.5 * torch.log1p((dt[3:] - 2.5) / 2.5)
        self.assertTrue(torch.allclose(comp[3:], expected_tail, atol=1e-6))

        torch.manual_seed(11)
        base_cfg = _tiny_config(
            use_input_time_features=True,
            use_input_velocity_feature=True,
            use_additive_time_token=True,
            use_target_dt_conditioning=True,
            use_time_conditioned_router=True,
            learnable_ctrope_freq=True,
            use_time_decay_bias=True,
            use_terminal_ode=True,
            ode_func_type="gated_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            ode_dt_compress_threshold=2.5,
            num_loop_steps=2,
            use_local_timescale=False,
        )
        base_model = MIRAForPrediction(base_cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            base_model.save_pretrained(tmp)
            lt_cfg = MIRAConfig.from_pretrained(tmp)
            lt_cfg.use_local_timescale = True
            lt_cfg.local_timescale_window = 4
            lt_model, info = MIRAForPrediction.from_pretrained(tmp, config=lt_cfg, output_loading_info=True)
            self.assertIn("model.time_encoder.local_scale_proj.weight", info["missing_keys"])
            lt_model.eval()
            vals = torch.randn(2, 12)
            tms = torch.cumsum(torch.rand(2, 12) + 0.3, dim=1)
            with torch.no_grad():
                p_base = mira_predict_autoregressive_norm(base_model, vals, tms, context_len=8, pred_len=4, use_cache=True)
                p_lt0 = mira_predict_autoregressive_norm(lt_model, vals, tms, context_len=8, pred_len=4, use_cache=True)
            self.assertLess((p_base - p_lt0).abs().max().item(), 1e-6)

            with torch.no_grad():
                lt_model.model.embed_layer.time_add_proj.weight.normal_(0.0, 0.2)
                lt_model.model.time_encoder.local_scale_proj.weight.normal_(0.0, 0.25)
            with torch.no_grad():
                p_c = mira_predict_autoregressive_norm(lt_model, vals, tms, context_len=8, pred_len=4, use_cache=True, ode_block_size=2)
                p_u = mira_predict_autoregressive_norm(lt_model, vals, tms, context_len=8, pred_len=4, use_cache=False, ode_block_size=2)
            self.assertLess((p_c - p_u).abs().max().item(), 1e-4)

            lt_model.train()
            out = lt_model(
                input_ids=vals[:, :10].unsqueeze(-1),
                time_values=tms[:, :10],
                next_target_time_values=tms[:, 10:11],
                labels=vals[:, 10:11].unsqueeze(-1),
                return_dict=True,
            )
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()
            self.assertIsNotNone(lt_model.model.time_encoder.local_scale_proj.weight.grad)
            self.assertGreater(lt_model.model.time_encoder.local_scale_proj.weight.grad.abs().sum().item(), 0.0)

    def test_round2_multilen_crop_and_traj_skip_dataset(self):
        np.random.seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            jpath = os.path.join(tmp, "long_r2.jsonl")
            with open(jpath, "w") as f:
                for i in range(6):
                    seq = (np.sin(np.linspace(0.0, 20.0, 600) + i) + 0.1 * i).tolist()
                    tm = np.arange(600, dtype=np.float64).tolist()
                    f.write(json.dumps({"sequence": seq, "time": tm}) + "\n")
            base = TimeAwareJSONLDataset(jpath)
            ds = TimeAwareWindowDataset(
                base,
                context_length=512,
                normalization_method="zero",
                dense_ode_supervision=True,
                ode_traj_anchors=4,
                ode_traj_horizon=16,
                aug_multilen_crop_prob=1.0,
                aug_traj_skip_prob=1.0,
                allow_short_sequences=True,
                window_stride=2048,
            )
            samples = [ds[i] for i in range(len(ds))]
            lengths = {len(s["input_ids"]) for s in samples}
            self.assertTrue(lengths.issubset({35, 67, 131, 259, 515}), f"Unexpected cropped lengths: {lengths}")
            saw_skip = False
            for s in samples:
                self.assertTrue(np.isfinite(s["input_ids"]).all())
                self.assertTrue(np.isfinite(s["labels"]).all())
                t_traj = s["traj_target_time_values"]
                msk = s["traj_loss_masks"]
                for m in range(t_traj.shape[0]):
                    valid_steps = int(msk[m].sum())
                    if valid_steps > 2:
                        dts = np.diff(t_traj[m, :valid_steps])
                        self.assertTrue((dts > 0).all())
                        if dts.max() > dts.min() * 1.5:
                            saw_skip = True
            self.assertTrue(saw_skip, "Expected aug_traj_skip_prob=1.0 to create multi-step gaps on long segments")
            batch = time_aware_collate_fn(samples)
            self.assertEqual(batch["input_ids"].shape[0], len(samples))
            self.assertEqual(batch["traj_labels"].shape[1:], (4, 16))

    def test_round2_block_rollout_loop3_and_grad_ckpt_bf16(self):
        torch.manual_seed(99)
        cfg = _tiny_config(
            num_hidden_layers=4,
            use_input_time_features=True,
            use_input_velocity_feature=True,
            use_additive_time_token=True,
            use_target_dt_conditioning=True,
            use_time_conditioned_router=True,
            learnable_ctrope_freq=True,
            use_time_decay_bias=True,
            use_local_timescale=True,
            local_timescale_window=4,
            use_terminal_ode=True,
            ode_func_type="gated_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            ode_traj_horizon=12,
            ode_traj_substeps=1,
            ode_anchor_residual=True,
            ode_dt_compress_threshold=2.5,
            block_rollout_steps=4,
            block_rollout_weight=0.5,
            num_loop_steps=3,
        )
        model = MIRAForPrediction(cfg)
        with torch.no_grad():
            model.ode_extrapolation_block.ode_func.out_proj.weight.normal_(0.0, 0.05)
            model.model.loop_controller.loop_out_gate.normal_(0.0, 0.2)
            model.model.time_encoder.local_scale_proj.weight.normal_(0.0, 0.1)

        with tempfile.TemporaryDirectory() as tmp:
            jpath = os.path.join(tmp, "blk_r2.jsonl")
            with open(jpath, "w") as f:
                for i in range(2):
                    seq = np.cos(np.linspace(0.0, 5.0, 28) + i).tolist()
                    tm = np.cumsum(np.full(28, 1.0) + 0.2 * i).tolist()
                    f.write(json.dumps({"sequence": seq, "time": tm}) + "\n")
            base = TimeAwareJSONLDataset(jpath)
            ds = TimeAwareWindowDataset(
                base,
                context_length=24,
                normalization_method="zero",
                dense_ode_supervision=True,
                ode_traj_anchors=2,
                ode_traj_horizon=12,
                allow_short_sequences=True,
            )
            batch = time_aware_collate_fn([ds[0], ds[1]])

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.to(dtype=torch.bfloat16)
        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                batch[k] = v.to(dtype=torch.bfloat16)
        model.train()
        out = model(**batch, return_dict=True)
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()
        self.assertIsNotNone(model.model.loop_controller.loop_out_gate.grad)
        self.assertGreater(model.model.loop_controller.loop_out_gate.grad[1].abs().sum().item(), 0.0)
        ls, le = cfg.get_loop_layer_range()
        self.assertIsNotNone(model.model.layers[ls].ffn_layer.loop_router_bias.grad)
        self.assertGreater(model.model.layers[ls].ffn_layer.loop_router_bias.grad[2].abs().sum().item(), 0.0)
        self.assertIsNotNone(model.ode_extrapolation_block.ode_func.out_proj.weight.grad)

    def test_round3_hybrid_film_step0_and_direct_head_bf16(self):
        torch.manual_seed(123)
        base_cfg = _tiny_config(
            num_hidden_layers=4,
            use_terminal_ode=True,
            ode_func_type="mlp",
            ode_solver_method="rk4",
            ode_num_steps=2,
            num_loop_steps=1,
        )
        base_model = MIRAForPrediction(base_cfg)
        with torch.no_grad():
            for p_base in base_model.ode_extrapolation_block.ode_func.parameters():
                p_base.normal_(0.0, 0.05)

        hyb_cfg = _tiny_config(
            num_hidden_layers=4,
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            num_loop_steps=3,
            direct_horizon_length=8,
            direct_head_hidden_dim=16,
            direct_loss_weight=0.5,
        )
        hyb_model = MIRAForPrediction(hyb_cfg)
        missing, unexpected = hyb_model.load_state_dict(base_model.state_dict(), strict=False)
        self.assertTrue(len(missing) > 0)
        self.assertEqual(unexpected, [])

        base_model.eval()
        hyb_model.eval()
        vals = torch.linspace(0.0, 1.0, 20).unsqueeze(0)
        times = torch.arange(20, dtype=torch.float32).unsqueeze(0)
        pred_base = mira_predict_autoregressive_norm(base_model, vals, times, context_len=16, pred_len=4, ode_block_size=4)
        pred_hyb = mira_predict_autoregressive_norm(hyb_model, vals, times, context_len=16, pred_len=4, ode_block_size=4)
        self.assertLess((pred_base - pred_hyb).abs().max().item(), 1e-5)

        pred_dir = mira_predict_direct_norm(hyb_model, vals, times, context_len=16, pred_len=4)
        self.assertEqual(pred_dir.reshape(1, -1).shape, (1, 4))
        self.assertTrue(torch.isfinite(pred_dir).all())

        with tempfile.TemporaryDirectory() as tmp:
            jpath = os.path.join(tmp, "hyb.jsonl")
            with open(jpath, "w") as f:
                for i in range(2):
                    seq = np.sin(np.linspace(0.0, 4.0, 32) + i).tolist()
                    tm = np.arange(32, dtype=np.float32).tolist()
                    f.write(json.dumps({"sequence": seq, "time": tm}) + "\n")
            base_ds = TimeAwareJSONLDataset(jpath)
            ds = TimeAwareWindowDataset(
                base_ds,
                context_length=24,
                normalization_method="zero",
                dense_ode_supervision=True,
                ode_traj_anchors=2,
                ode_traj_horizon=8,
                direct_horizon_length=8,
                allow_short_sequences=True,
            )
            batch = time_aware_collate_fn([ds[0], ds[1]])

        hyb_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hyb_model.enable_input_require_grads()
        hyb_model.to(dtype=torch.bfloat16)
        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                batch[k] = v.to(dtype=torch.bfloat16)
        hyb_model.train()
        out = hyb_model(**batch, return_dict=True)
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()
        self.assertGreater(hyb_model.ode_extrapolation_block.ode_func.residual_ode.out_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(hyb_model.ode_extrapolation_block.ode_func.net[-1].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(hyb_model.direct_head.out_layer.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(hyb_model.model.loop_controller.loop_out_gate.grad[1].abs().sum().item(), 0.0)

    def test_round3_trainer_tb_metrics_and_orjson_loader(self):
        torch.manual_seed(77)
        cfg = _tiny_config(
            num_hidden_layers=4,
            use_additive_time_token=True,
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            num_loop_steps=2,
            direct_horizon_length=4,
            direct_loss_weight=0.5,
            learnable_ctrope_freq=True,
            use_cache=False,
        )
        model = MIRAForPrediction(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            jpath = os.path.join(tmp, "tb_test.jsonl")
            rows = []
            for i in range(4):
                seq = np.cos(np.linspace(0.0, 5.0, 28) + i).tolist()
                tm = np.cumsum(np.full(28, 1.0)).tolist()
                rows.append({"sequence": seq, "time": tm})
            with open(jpath, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            base_ds = TimeAwareJSONLDataset(jpath)
            self.assertEqual(len(base_ds.data), 4)
            ds = TimeAwareWindowDataset(
                base_ds,
                context_length=24,
                normalization_method="zero",
                dense_ode_supervision=True,
                ode_traj_anchors=2,
                ode_traj_horizon=4,
                direct_horizon_length=4,
                allow_short_sequences=True,
            )
            args = MIRATrainingArguments(
                output_dir=os.path.join(tmp, "out"),
                per_device_train_batch_size=2,
                gradient_accumulation_steps=1,
                max_steps=2,
                learning_rate=1e-4,
                new_module_lr_multiplier=10.0,
                logging_steps=1,
                logging_first_step=True,
                report_to=[],
                save_strategy="no",
            )
            trainer = MIRATrainer(
                model=model,
                args=args,
                train_dataset=ds,
                data_collator=time_aware_collate_fn,
            )
            trainer.train()
            step_logs = [entry for entry in trainer.state.log_history if "loss" in entry]
            self.assertGreaterEqual(len(step_logs), 2)
            for key in ("loss_ar", "loss_traj", "loss_direct", "loss_aux", "lr_backbone", "lr_new", "gate_loop_abs", "ode_res_abs", "ode_net_abs", "direct_head_abs", "ctrope_freq_mean", "time_add_abs"):
                self.assertIn(key, step_logs[-1], f"Missing logged metric: {key}")
                self.assertTrue(np.isfinite(step_logs[-1][key]))


    def test_round4_harmonic_context_query_ode_identity_causality_and_grad(self):
        torch.manual_seed(42)
        base_cfg = _tiny_config(
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            ode_traj_horizon=8,
            ode_traj_loss_weight=1.0,
            block_rollout_steps=4,
            block_rollout_weight=0.3,
            use_local_timescale=True,
            num_loop_steps=2,
            use_cache=False,
        )
        r4_cfg = _tiny_config(
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            ode_traj_horizon=8,
            ode_traj_loss_weight=1.0,
            block_rollout_steps=4,
            block_rollout_weight=0.3,
            use_local_timescale=True,
            num_loop_steps=2,
            ode_harmonic_rank=8,
            ode_context_query_dim=32,
            ode_context_query_len=16,
            ode_context_query_heads=4,
            ode_traj_slope_weight=0.15,
            use_cache=False,
        )
        base_model = MIRAForPrediction(base_cfg).eval()
        r4_model = MIRAForPrediction(r4_cfg).eval()
        missing, unexpected = r4_model.load_state_dict(base_model.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(len(missing) > 0)
        for k in missing:
            self.assertTrue(MIRAForPrediction.is_new_module_param(k), f"Missing key not flagged as new: {k}")

        B, L, H = 2, 24, 6
        x = torch.randn(B, L)
        dt = torch.rand(B, L - 1) * 1.5 + 0.3
        t = torch.cat([torch.zeros(B, 1), torch.cumsum(dt, dim=1)], dim=1)
        t_fut = t[:, -1:] + torch.cumsum(torch.rand(B, H) * 1.2 + 0.4, dim=1)
        attn = torch.ones(B, L, dtype=torch.long)
        with torch.no_grad():
            out_base = base_model(input_ids=x, time_values=t, attention_mask=attn, future_time_values=t_fut)
            out_r4 = r4_model(input_ids=x, time_values=t, attention_mask=attn, future_time_values=t_fut)
        self.assertLess(float((out_base.logits - out_r4.logits).abs().max().item()), 1e-6)

        harm = r4_model.ode_extrapolation_block.harmonic_ode
        with torch.no_grad():
            harm.rot_gate.fill_(0.7)
            h_test = torch.randn(4, r4_cfg.hidden_size)
            a_test = torch.randn(4, r4_cfg.hidden_size)
            harm.phase_proj.weight.zero_()
            dh_rot = harm(torch.tensor([3.5] * 4), h_test, h_anchor=a_test)
            eps = harm.norm.variance_epsilon
            h_n = h_test * torch.rsqrt(h_test.pow(2).mean(-1, keepdim=True) + eps) * harm.norm.weight
            dot = (h_n * dh_rot).sum(dim=-1)
            self.assertLess(float(dot.abs().max().item()), 1e-5)

        ctrl = r4_model.ode_extrapolation_block.context_controller
        with torch.no_grad():
            ctrl.drive_out.weight.normal_(0.0, 0.05)
            ctrl.readout_out.weight.normal_(0.0, 0.05)
            h_all = torch.randn(B, L, r4_cfg.hidden_size)
            h_all_pert = h_all.clone()
            anchor = torch.tensor([10, 12], dtype=torch.long)
            h_all_pert[0, 11:, :] += 1e5
            h_all_pert[1, 13:, :] += 1e5
            b_idx = torch.arange(B, dtype=torch.long)
            ch1, ct1, cm1 = MIRAForPrediction._extract_causal_context(h_all, t, attn, b_idx, anchor, 16)
            ch2, ct2, cm2 = MIRAForPrediction._extract_causal_context(h_all_pert, t, attn, b_idx, anchor, 16)
            t_anc = t[b_idx, anchor]
            t_tar = t_anc.unsqueeze(1) + torch.arange(1, H + 1, dtype=torch.float32).unsqueeze(0)
            y1 = r4_model.ode_extrapolation_block.forward_trajectory(
                h_all[b_idx, anchor], t_anc, t_tar, ctx_hidden=ch1, ctx_times=ct1, ctx_mask=cm1
            )
            y2 = r4_model.ode_extrapolation_block.forward_trajectory(
                h_all_pert[b_idx, anchor], t_anc, t_tar, ctx_hidden=ch2, ctx_times=ct2, ctx_mask=cm2
            )
            self.assertEqual(float((y1 - y2).abs().max().item()), 0.0)

        if torch.cuda.is_available():
            r4_gpu = MIRAForPrediction(r4_cfg).to(device="cuda", dtype=torch.bfloat16).train()
            xg = x.to(device="cuda", dtype=torch.bfloat16)
            tg = t.to(device="cuda", dtype=torch.float32)
            attng = attn.to(device="cuda")
            lbl = torch.randn(B, L, device="cuda", dtype=torch.bfloat16)
            lmask = torch.ones(B, L, device="cuda", dtype=torch.float32)
            t_next = torch.cat([tg[:, 1:], tg[:, -1:] + 1.0], dim=1)
            anc_idx = torch.tensor([[10], [10]], device="cuda", dtype=torch.long)
            t_traj = tg[:, 11:19].unsqueeze(1)
            y_traj = torch.randn(B, 1, 8, device="cuda", dtype=torch.bfloat16)
            m_traj = torch.ones(B, 1, 8, device="cuda", dtype=torch.float32)
            out = r4_gpu(
                input_ids=xg,
                time_values=tg,
                attention_mask=attng,
                labels=lbl,
                loss_masks=lmask,
                next_target_time_values=t_next,
                traj_anchor_indices=anc_idx,
                traj_target_time_values=t_traj,
                traj_labels=y_traj,
                traj_loss_masks=m_traj,
            )
            self.assertTrue(torch.isfinite(out.loss).item())
            self.assertIn("loss_slope", r4_gpu._last_loss_metrics)
            self.assertIn("loss_rollout", r4_gpu._last_loss_metrics)
            out.loss.backward()
            for pname in [
                "ode_extrapolation_block.harmonic_ode.phase_proj.weight",
                "ode_extrapolation_block.context_controller.drive_out.weight",
                "ode_extrapolation_block.context_controller.readout_out.weight",
            ]:
                param = dict(r4_gpu.named_parameters())[pname]
                self.assertIsNotNone(param.grad, f"No grad for {pname}")
                self.assertTrue(torch.isfinite(param.grad).all().item())
                self.assertGreater(float(param.grad.abs().sum().item()), 0.0, f"Zero grad for {pname}")


    def test_round5_var_drop_multiscale_rollout_and_fft_loss(self):
        class _DummyDS:
            def __len__(self): return 1
            def __getitem__(self, i):
                return {"sequence": np.linspace(0.0, 10.0, 200, dtype=np.float32), "time": np.arange(200, dtype=np.float32), "mask": np.ones(200, dtype=np.float32)}
        np.random.seed(123)
        wds = TimeAwareWindowDataset(
            dataset=_DummyDS(),
            context_length=128,
            aug_drop_prob=0.05,
            aug_drop_prob_max=0.45,
            allow_short_sequences=True,
            window_stride=256,
        )
        lens = [int(wds[0]["attention_mask"].sum()) for _ in range(30)]
        self.assertIn(128, lens, "Expected some 100% clean regular windows")
        self.assertLess(min(lens), 100, "Expected some heavily dropped irregular windows")

        cfg = _tiny_config(
            use_terminal_ode=True,
            ode_func_type="hybrid_film",
            ode_solver_method="rk4",
            ode_num_steps=2,
            ode_traj_horizon=32,
            ode_traj_loss_weight=1.0,
            ode_harmonic_rank=8,
            ode_context_query_dim=32,
            ode_context_query_len=64,
            ode_context_query_heads=4,
            ode_traj_slope_weight=0.15,
            ode_traj_fft_weight=0.15,
            block_rollout_steps=16,
            block_rollout_multiscale=True,
            block_rollout_weight=0.30,
            use_local_timescale=True,
            num_loop_steps=2,
            use_cache=False,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        m = MIRAForPrediction(cfg).to(device=device, dtype=dtype).train()
        B, L, H = 2, 64, 32
        x = torch.randn(B, L, device=device, dtype=dtype)
        t0 = torch.arange(L, device=device, dtype=torch.float32)
        dt1 = torch.tensor([0.2 if i % 2 == 0 else 3.5 for i in range(L - 1)], device=device)
        t1 = torch.cat([torch.zeros(1, device=device), torch.cumsum(dt1, dim=0)])
        t = torch.stack([t0, t1], dim=0)
        attn = torch.ones(B, L, device=device, dtype=torch.long)
        lbl = torch.randn(B, L, device=device, dtype=dtype)
        lmask = torch.ones(B, L, device=device, dtype=torch.float32)
        t_next = torch.cat([t[:, 1:], t[:, -1:] + 1.0], dim=1)
        anc = torch.tensor([[20], [20]], device=device, dtype=torch.long)
        t_traj = torch.stack([t0[21:21+H], t1[21:21+H]], dim=0).unsqueeze(1)
        y_traj = torch.randn(B, 1, H, device=device, dtype=dtype)
        m_traj = torch.ones(B, 1, H, device=device, dtype=torch.float32)
        out = m(
            input_ids=x, time_values=t, attention_mask=attn, labels=lbl, loss_masks=lmask,
            next_target_time_values=t_next, traj_anchor_indices=anc, traj_target_time_values=t_traj,
            traj_labels=y_traj, traj_loss_masks=m_traj,
        )
        self.assertTrue(torch.isfinite(out.loss).item())
        self.assertIn("loss_fft", m._last_loss_metrics)
        out.loss.backward()

        irreg_only = m._compute_traj_fft_loss(
            torch.randn(1, H, 1, device=device),
            torch.randn(1, H, device=device),
            torch.ones(1, H, device=device),
            t1[21:21+H].unsqueeze(0),
        )
        self.assertIsNone(irreg_only)


    def test_round6_kv_cache_ode_ctx_equivalence_and_causal_traj_norm(self):
        torch.manual_seed(123)
        cfg = MIRAConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_experts=2,
            num_experts_per_tok=1,
            use_terminal_ode=True,
            ode_solver_method="rk4",
            ode_num_steps=2,
            ode_func_type="hybrid_film",
            ode_harmonic_rank=4,
            ode_context_query_dim=16,
            ode_context_query_len=32,
            ode_context_query_heads=2,
            time_aware_rotary=True,
            time_scale_method="median_dt",
            time_snap="none",
            use_input_time_features=True,
            use_local_timescale=True,
        )
        model = MIRAForPrediction(cfg).eval()
        with torch.no_grad():
            model.ode_extrapolation_block.context_controller.drive_out.weight.normal_(0.0, 0.2)
            model.ode_extrapolation_block.context_controller.readout_out.weight.normal_(0.0, 0.2)

        vals = torch.randn(2, 48)
        times = torch.arange(48, dtype=torch.float32).unsqueeze(0).expand(2, -1).clone()
        times[1] = torch.cumsum(torch.full((48,), 1.0) + 0.3 * torch.rand(48), dim=0)

        p_cached = mira_predict_autoregressive_norm(
            model, vals, times, context_len=24, pred_len=24,
            use_cache=True, use_ode=True, ode_block_size=8,
        )
        p_uncached = mira_predict_autoregressive_norm(
            model, vals, times, context_len=24, pred_len=24,
            use_cache=False, use_ode=True, ode_block_size=8,
        )
        diff = float((p_cached - p_uncached).abs().max().item())
        self.assertLess(diff, 1e-4, f"KV-cached ODE ctx diverged from uncached: max_abs_diff={diff}")

        class _PairDS:
            def __init__(self, seq):
                self._s = seq
            def __len__(self):
                return 1
            def __getitem__(self, idx):
                return {"sequence": self._s, "time": np.arange(len(self._s), dtype=np.float32), "mask": np.ones(len(self._s), dtype=np.int32)}

        base_seq = np.sin(np.linspace(0, 20, 257)).astype(np.float32) + np.linspace(0, 1.0, 257, dtype=np.float32)
        mod_seq = base_seq.copy()
        mod_seq[-32:] += 2.5
        ds1 = TimeAwareWindowDataset(
            _PairDS(base_seq), context_length=256, normalization_method="zero",
            ode_traj_anchors=2, ode_traj_horizon=32, causal_traj_norm=True,
        )
        ds2 = TimeAwareWindowDataset(
            _PairDS(mod_seq), context_length=256, normalization_method="zero",
            ode_traj_anchors=2, ode_traj_horizon=32, causal_traj_norm=True,
        )
        np.random.seed(7); s1 = ds1[0]
        np.random.seed(7); s2 = ds2[0]
        n_stat = 257 - 32
        self.assertTrue(np.allclose(s1["input_ids"][:n_stat], s2["input_ids"][:n_stat], atol=1e-6))
        self.assertEqual(int(s1["traj_anchor_indices"][0]), n_stat - 1)


    def test_calendar_a1_a2_iso_parsing_step0_kv_cache_and_dropout(self):
        from MIRA.models.utils_time_normalization import (
            parse_time_input_to_unix_and_rel,
            compute_calendar_features_np,
        )
        iso_ts = [f"2020-07-01 {h:02d}:00:00" for h in range(24)] + [f"2020-07-02 {h:02d}:00:00" for h in range(24)]
        rel_iso, unix_iso = parse_time_input_to_unix_and_rel(iso_ts)
        self.assertIsNotNone(unix_iso)
        self.assertTrue(np.allclose(np.diff(rel_iso), 3600.0))
        rel_plain, unix_plain = parse_time_input_to_unix_and_rel(np.arange(48, dtype=np.float64))
        self.assertIsNone(unix_plain)
        cf = compute_calendar_features_np(unix_iso, dt_sec=3600.0, has_calendar=True)
        self.assertEqual(cf.shape, (48, 12))
        self.assertTrue(np.allclose(cf[:24, 2], cf[24:, 2], atol=1e-5))
        self.assertTrue(np.allclose(cf[:, 11], 1.0))

        torch.manual_seed(42)
        base_kw = dict(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, num_experts=2, num_experts_per_tok=1,
            use_terminal_ode=True, ode_solver_method="rk4", ode_num_steps=2, ode_func_type="hybrid_film",
            ode_harmonic_rank=4, ode_context_query_dim=16, ode_context_query_len=32, ode_context_query_heads=2,
            time_aware_rotary=True, time_scale_method="median_dt", time_snap="none",
            use_input_time_features=True, use_local_timescale=True,
        )
        m_base = MIRAForPrediction(MIRAConfig(**base_kw)).eval()
        m_cal = MIRAForPrediction(MIRAConfig(**base_kw, use_calendar_features=True, calendar_hidden_dim=16, use_calendar_ctx_attn=True)).eval()
        m_cal.load_state_dict(m_base.state_dict(), strict=False)
        vals = torch.randn(2, 48)
        times = torch.arange(48, dtype=torch.float32).unsqueeze(0).expand(2, -1) * 3600.0
        p_base = mira_predict_autoregressive_norm(m_base, vals, times, 24, 24, use_cache=True, use_ode=True, ode_block_size=8)
        p_cal0 = mira_predict_autoregressive_norm(m_cal, vals, times, 24, 24, use_cache=True, use_ode=True, ode_block_size=8, raw_timestamps=iso_ts)
        self.assertLess(float((p_base - p_cal0).abs().max().item()), 1e-5)

        with torch.no_grad():
            m_cal.model.calendar_input_out.weight.normal_(0.0, 0.2)
            ctrl = m_cal.ode_extrapolation_block.context_controller
            ctrl.drive_out.weight.normal_(0.0, 0.2)
            ctrl.readout_out.weight.normal_(0.0, 0.2)
            ctrl.cal_q_proj.weight.normal_(0.0, 0.2)
            ctrl.cal_drive_out.weight.normal_(0.0, 0.2)
            ctrl.cal_read_out.weight.normal_(0.0, 0.2)
            ctrl.cal_phase_weight.normal_(0.0, 0.5)

        zero_cal = torch.zeros(2, 48, 12)
        p_none = mira_predict_autoregressive_norm(m_cal, vals, times, 24, 24, use_cache=True, use_ode=True, ode_block_size=8)
        p_zero = mira_predict_autoregressive_norm(m_cal, vals, times, 24, 24, use_cache=True, use_ode=True, ode_block_size=8, calendar_features=zero_cal)
        self.assertLess(float((p_none - p_zero).abs().max().item()), 1e-5)

        p_iso_c = mira_predict_autoregressive_norm(m_cal, vals, times, 24, 24, use_cache=True, use_ode=True, ode_block_size=8, raw_timestamps=iso_ts)
        p_iso_u = mira_predict_autoregressive_norm(m_cal, vals, times, 24, 24, use_cache=False, use_ode=True, ode_block_size=8, raw_timestamps=iso_ts)
        self.assertLess(float((p_iso_c - p_iso_u).abs().max().item()), 1e-4)
        self.assertGreater(float((p_iso_c - p_none).abs().max().item()), 1e-3)

        with tempfile.TemporaryDirectory() as td:
            jp = os.path.join(td, "cal.jsonl")
            with open(jp, "w") as f:
                for i in range(4):
                    rec = {
                        "sequence": np.sin(np.linspace(0, 12, 80) + i).tolist(),
                        "time": (np.arange(80) * 3600.0).tolist(),
                        "start_ts": 1593561600.0 + i * 86400.0,
                    }
                    f.write(json.dumps(rec) + "\n")
            raw_ds = TimeAwareJSONLDataset(jp)
            win_ds = TimeAwareWindowDataset(
                raw_ds, context_length=64, normalization_method="zero",
                dense_ode_supervision=True, ode_traj_anchors=2, ode_traj_horizon=16,
                causal_traj_norm=True, use_calendar_features=True, calendar_dropout_prob=0.0,
                allow_short_sequences=True, window_stride=128,
            )
            batch = time_aware_collate_fn([win_ds[i] for i in range(len(win_ds))])
            self.assertIn("calendar_features", batch)
            self.assertIn("traj_calendar_features", batch)
            m_cal.config.block_rollout_steps = 8
            m_cal.config.ode_traj_loss_weight = 1.0
            m_cal.train()
            out = m_cal(**batch)
            out.loss.backward()
            self.assertIsNotNone(m_cal.model.calendar_input_out.weight.grad)
            self.assertIsNotNone(m_cal.ode_extrapolation_block.context_controller.cal_phase_weight.grad)
            self.assertGreater(float(m_cal.ode_extrapolation_block.context_controller.cal_phase_weight.grad.abs().sum().item()), 0.0)

if __name__ == "__main__":
    unittest.main()
