<div align="center">
  <h2><b>(NeurIPS '25) MIRA: Medical Time Series Foundation Model for Real-World Health Data </b></h2>
</div>

<div align="center">

**[<a href="https://arxiv.org/abs/2506.07584">Paper Page</a>]**

</div>

## Overview
MIRA is a foundation model for medical time-series, designed to learn a unified representation space across heterogeneous clinical datasets and support zero-shot forecasting in real-world healthcare settings. Unlike conventional time-series models that operate on fixed sampling rates or task-specific feature spaces, MIRA is built to handle irregular and clinically diverse signals natively. By combining continuous-time encoding, frequency-aware specialization, and neural dynamics modeling, MIRA generalizes robustly across conditions.

MIRA is pretrained on 454B time points collected from large-scale clinical corpora spanning both ICU physiological signals and hospital EHR time-series, covering a rich range of sampling frequencies (minute-level vitals, hourly labs, waveform segments, and multi-day clinical indicators). This large and heterogeneous training distribution allows MIRA to serve as a unified backbone capable of strong out-of-distribution generalization. In extensive evaluations, MIRA achieves state-of-the-art zero-shot forecasting performance across diverse clinical benchmarks. Compared with existing foundation models, MIRA obtains SOTA results on 4 of 5 out-of-distribution evaluation settings on standard baselines—demonstrating strong robustness under dataset shift, irregular sampling, and multimodal temporal variations.

**Key features**
- Continuous-Time Rotary Positional Encoding (CT-RoPE)
Provides a principled way to embed irregular timestamps while preserving temporal geometry, enabling robust reasoning across arbitrary sampling patterns.
- Frequency-specialized Mixture-of-Experts
Allows different experts to specialize on physiological signs, improving transfer across diverse clinical signals.
- Neural ODE Extrapolation
Models latent dynamics continuously over time, enabling forecasting at arbitrary future timestamps.

<p align="center">
  <img src="images/Model_Architecture.png" width="720"/>
</p>

---

## Installation

Install Python 3.10+, and then install the dependencies:

```shell
pip install -r requirements.txt
pip install torchdiffeq
```

**Note: MIRA includes built-in PyTorch `rk4`/`heun` ODE solvers (`--ode_solver_method rk4`); `torchdiffeq` is only required for adaptive solvers such as `dopri5`.**

---
## Data Preparation

### Data format example

Each line represents one sample and must contain at least `sequence` and
`time` fields:

``` json
{"sequence": [1.0, 1.2, 0.8, ...], "time": [0.12, 0.22, 0.41, ...], "mask": [1,1,1,...]}
{"sequence": [5.1, 5.0, 5.3, ...], "time": [1, 2.1, 3.1, ...], "mask": [1,1,1,...]}
{"sequence": [2.4, 2.6, 2.1, ...], "time": [0, 3600, 7200, ...], "start_ts": "2024-07-01 00:00:00"}
```
`start_ts` (Unix seconds or ISO-8601 string) is optional; when provided alongside elapsed seconds in `time`, it activates the continuous calendar side-channel.
---
## Training

MIRA can be trained on either CPU or GPU environments. The training script automatically handles model initialization, dataset loading, and checkpointing. Below we provide example commands for common setups. For training on irregular medical data:

```bash
python torch_dist_run.py main.py \
  --from_scratch \
  -d ./yourdata.jsonl \
  --output_path ./saveyoucheckpoints \
  --save_steps 10000 \
  --save_strategy steps \
  --save_total_limit 10 \
  --save_only_model \
  --precision bf16 \
  --time_aware_dataset \
  --time_aware_rotary
```

### CPU

If you prefer to train on CPU, simply point the script to your dataset directory:
```bash
python main.py -d <data_path>
```

### GPU
The project includes a lightweight launcher that wraps PyTorch distributed training. On a machine with one or multiple GPUs, launch training via:
```bash
python torch_dist_run.py main.py -d <data_path>
```

For multi-node setups, standard PyTorch elastic variables must be configured.

```bash
export MASTER_ADDR=<master_addr>
export MASTER_PORT=<master_port>
export WORLD_SIZE=<world_size>
export RANK=<rank>
python torch_dist_run.py main.py -d <data_path>
```

To training from scratch, please include the --from_scratch argument in your command. 

```bash
python torch_dist_run.py main.py -d <data_path> --from_scratch
```

For full argument list:

```bash
python main.py --help
```


## Inference

Use `mira_predict_autoregressive_norm` for strictly causal zero-shot forecasting (both value and time normalization statistics are computed solely from the observed context `[:context_len]`, and predictions are automatically denormalized back to the original value scale).

```python
import torch
from MIRA.models.modeling_mira import MIRAForPrediction
from MIRA.models.mira_inference import mira_predict_autoregressive_norm

ckpt_path = "MIRA-Mode/MIRA-1215"  # Hugging Face repo ID or local checkpoint path
model = MIRAForPrediction.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16).cuda().eval()

C, P = 512, 96  # context length, forecast horizon
hist_vals = torch.randn(C)  # [C] or [B, C]

# 1. Regular uniform series (omit `times` -> defaults to 0, 1, ..., C+P-1)
preds = mira_predict_autoregressive_norm(
    model,
    values=hist_vals,
    context_len=C,
    pred_len=P,
    ode_block_size=96,  # 48 or 96 recommended for horizon 96; 16 for short horizons
)

# 2. Irregular continuous-time series (arbitrary context + future query timestamps)
# `times` has shape [C + P] or [B, C + P]: times[:C] observed, times[C:C+P] future query points
preds_irreg = mira_predict_autoregressive_norm(
    model,
    values=hist_vals,
    times=all_times,
    context_len=C,
    pred_len=P,
    ode_block_size=48,
)

# 3. Optional calendar / absolute timestamps (ISO-8601 date strings or start_ts + elapsed seconds)
# Pass `raw_timestamps` (length C + P) OR `times` (elapsed seconds) + `start_ts`
preds_cal = mira_predict_autoregressive_norm(
    model,
    values=hist_vals,
    raw_timestamps=iso_timestamps,  # e.g., ["2024-07-01 00:00:00", "2024-07-01 01:00:00", ...]
    context_len=C,
    pred_len=P,
    ode_block_size=48,
)
```

### Time Input Handling

| Input Format | How to Pass | Behavior |
| :--- | :--- | :--- |
| **Uniform grid (no timestamps)** | Omit `times` and `raw_timestamps` | Auto-generates `0, 1, ..., C+P-1`; calendar side-channel disabled (`has_calendar = 0`, exact zero). |
| **Irregular relative timestamps** | `times` (`float32`, length `C + P`) | Causal `median_dt` normalization on `times[:C]`; calendar side-channel disabled (`has_calendar = 0`). |
| **ISO-8601 date strings / `datetime`** | `raw_timestamps` (length `C + P`) | Parsed in `float64` UTC seconds to relative offsets + 12-dim continuous calendar features (`1h/12h/24h/7d/365.24d` sin/cos + `log1p(dt_sec)/12`). |
| **Relative seconds + `start_ts`** | `times` (seconds) + `start_ts` (ISO or Unix) | Same continuous calendar features; equivalent to passing ISO strings. |
| **Unix epoch (s / ms / ns)** | `raw_timestamps` (`float64` array `> 3e8`) | Auto-detects unit (`s`/`ms`/`ns`) and derives both relative offsets and calendar features. |

> **Practical guidance:** For dense uniform series without missingness, omitting calendar timestamps (`has_calendar = 0`) is recommended; passing absolute timestamps is most beneficial under heavy irregular missingness or strongly calendar-aligned schedules. Use `ode_block_size=48` or `96` for long horizons (`512->96`) and `ode_block_size=16` for short horizons (`24->6` to `128->16`).

You can also refer to:

```bash
python model_eval.py
```

## Datasets

> **Note:** All datasets used in this project are clinical or physiological time-series datasets. Because these datasets contain sensitive human subject information, they are governed by strict data-use agreements (DUA) and protected access policies. Therefore, the raw datasets cannot be redistributed in this repository. You must apply for access through the official data providers listed below.

- **MIMIC** — 
Access link: https://physionet.org/content/mimiciv/
- **WAVES Pediatric Waveform Database** — 
Access link: https://redivis.com/WAVES/datasets
- **PTB-XL** — 
Access link: https://physionet.org/content/ptb-xl/1.0.3/
- **Sleep-EDF** — 
Access link: https://physionet.org/content/sleep-edfx/1.0.0/

## Performance

### Out-of-Distribution Generalization

Generalization is essential for real-world medical AI systems.  Unlike domain-specific time-series models that require retraining, MIRA provides **zero-shot forecasting capabilities** on new hospitals, new patient cohorts, and new physiological variables—without any fine-tuning. 

This makes MIRA particularly suitable for:
- health systems with limited labeled data  
- rapid deployment on unseen clinical tasks 


<p align="center">
  <img src="images/outofdistribution.png" width="55%">
</p>

To evaluate its robustness, we test MIRA on **unseen downstream clinical datasets** that do not overlap with the 454B time points used during pre-training (covering ICU physiological waveforms and hospital EHR time-series). The figure reports the **average RMSE across a diverse collection of medical forecasting tasks**, comparing MIRA against recent foundation models.  **MIRA achieves the best overall OOD performance**, outperforming all baselines on out-of-distribution settings.  

### Frequency-Specialized Mixture-of-Experts (MoE)

To understand how MIRA allocates computation across different temporal resolutions, we visualize the **expert gating patterns** on two datasets with **distinct time frequencies**:

- **CDC-IHA** — weekly epidemiological signals (low-frequency)  
- **MIT-BIH Arrhythmia** — ~250Hz ECG waveforms (high-frequency)

<table>
<tr>
<td align="center"><b>CDC-IHA (Weekly)</b><br>
<img src="images/CDC-IHA_moe.png" width="80%">
</td>
<td align="center"><b>MIT-BIH (High-Frequency)</b><br>
<img src="images/MiT-BIH_moe.png" width="80%">
</td>
</tr>
</table>

The MoE module in MIRA exhibits **clear selective activation**, showing that different experts specialize in different temporal regimes. The gating heatmap shows that CDC-IHA predominantly activates a small, consistent subset of experts across layers.  This reflects **low-frequency specialization**, where long-horizon patterns dominate and only a few experts handle the smoother temporal dynamics. In contrast, MIT-BIH exhibits much more **distributed expert routing**, with activations spread across many experts and layers.   This corresponds to modeling fine-grained, high-resolution physiological waveforms.

## Citation

> Please let us know if you find out a mistake or have any suggestions!

> If you find the MIRA models helpful in your research, please consider to star this repository and cite the
> corresponding [paper](https://arxiv.org/abs/2506.07584):

```
@article{li2025mira,
  title={MIRA: Medical Time Series Foundation Model for Real-World Health Data},
  author={Li, Hao and Deng, Bowen and Xu, Chang and Feng, Zhiyuan and Schlegel, Viktor and Huang, Yu-Hao and Sun, Yizheng and Sun, Jingyuan and Yang, Kailai and Yu, Yiyao and others},
  journal={arXiv preprint arXiv:2506.07584},
  year={2025}
}
```

# Project

> This repo has been populated by an initial template to help get you started. Please
> make sure to update the content to build a great experience for community-building.

As the maintainer of this project, please make a few updates:

- Improving this README.MD file to provide a great experience
- Updating SUPPORT.MD with content about this project's support experience
- Understanding the security reporting process in SECURITY.MD
- Remove this section from the README

## Contributing

This project welcomes contributions and suggestions.  Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.

