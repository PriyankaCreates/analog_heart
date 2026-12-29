# Tin Man

[![Tests](https://github.com/PriyankaCreates/tin-man/actions/workflows/tests.yml/badge.svg)](https://github.com/PriyankaCreates/tin-man/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PriyankaCreates/tin-man/blob/main/notebooks/demo.ipynb) ![Data](https://img.shields.io/badge/data-PTB--XL%201.0.3-blue) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Can a heart-attack detector run on cheap, imperfect analog memory chips? I put a 12-lead ECG model on simulated phase-change memory, few-level, stuck-device and noisy hardware, and measured what breaks, what fixes it, and what it costs in missed heart attacks and false alarms.**

*Why "Tin Man"?* In *The Wonderful Wizard of Oz*, the Tin Man is a man made of metal who wants a heart. This project gives a metal memory chip a heart detector, and asks whether it stays reliable once the chip's weights are imperfect.

![On a simulated PCM chip the model still ranks ECGs well, but its alarm threshold drifts until it flags everyone. Drift compensation or a label-free batch-norm recalibration fixes it.](figures/headline.png)

## Headline findings

1. **The model keeps ranking ECGs well; its alarm threshold is what breaks.** On a simulated phase-change-memory (PCM) chip with no drift compensation, AUROC slips only from 0.975 to 0.957 a day after programming. But at the threshold set at the factory (90% specificity), false alarms jump from 9 to 75 per 100 normal ECGs within a day, and after a month the chip flags every normal ECG as a heart attack. Conductance drift shrinks the weights, the digital batch-norm layers no longer match them, and the average output for a normal ECG rises from -5.7 to -1.1 (logit) in a day.
2. **Drift compensation holds the threshold, and a label-free recalibration on top restores it fully.** Global drift compensation (one scalar per layer) keeps false alarms at 14 per 100 after a year. Re-estimating batch-norm statistics on the chip from unlabeled ECGs the model never trained on, on top of that, brings the standard model back to 91% specificity and 92% sensitivity even after ten years (ideal weights: 91% and 93%). The batch-norm recalibration alone, without drift compensation, slows the drift but does not stop it: 83% specificity after a year. Averaging 8 device pairs per weight also helps (false alarms after a year with compensation: 15 down to 9 per 100), at 8x the area. Hardware-aware training on its own does **not** replace drift compensation.
3. **Noise-aware training with weight clipping makes the model much harder to break, at no cost on ideal hardware.** It matches standard training on ideal weights (AUROC 0.976 vs 0.975). At 20% weight noise it keeps AUROC at 0.965 vs 0.873; with 5% of devices stuck, 0.954 vs 0.761 (the unluckiest chip in 20: 0.944 vs 0.640); on binary devices with only 2 conductance levels, 0.928 vs 0.544. Clipping is what makes binary devices work: the same 10% noise training without clipping collapses to 0.45.
4. **Where it breaks: stuck devices.** They are the harshest fault, because most stuck cells sit at full conductance and turn small weights into the largest ones. With just 1% stuck, false alarms at the standard model's factory threshold already rise to 42 per 100 normal ECGs. At 5%, even with the threshold re-picked per chip at 90% specificity, the standard model catches only 46% of heart attacks and the noise-aware model 86%, against 93% on ideal weights. At 10%, close to the rate measured on a fabricated RRAM chip, the best model falls to AUROC 0.904 and no recipe here is fit for use.

Every number above comes from code in this repo, run on the public PTB-XL dataset: 4 training recipes x 5 seeds, every fault level scored on 6 independently simulated chips per model. This is a simulation study, not a medical device. See [Limitations](#limitations-and-where-it-breaks).

## Why this project

Most ECG deep-learning portfolio projects stop at an accuracy number on a GPU. Real wearables are limited by energy, and analog in-memory computing is one of the most promising routes to always-on inference at very low power. Papers on analog hardware usually report top-1 accuracy on image benchmarks. A clinical detector needs different questions answered:

- Which number fails first: the ranking (AUROC) or the operating point a device ships with?
- How many **missed heart attacks** and **false alarms** does each kind of hardware fault cost?
- Which fixes work, and which ones need labelled data that a deployed device will not have?
- What happens on the **unlucky chip**, not just the average one?

## What is being tested

Analog in-memory computing stores a neural network's weights as the conductances of memory devices (phase-change memory, RRAM, and similar) and does the multiply-accumulate in the memory array itself. That promises very low energy, which is attractive for always-on wearables such as ECG patches. The price is that the weights are no longer exact: devices are programmed imprecisely, drift after programming, hold only a few conductance levels, or get stuck.

This repo asks one practical question: **if a heart-attack (myocardial infarction, MI) detector runs on such a chip, what actually breaks, and what fixes it?**

- **Data:** PTB-XL 1.0.3 (Wagner et al., 2020), 12-lead, 10 s, 100 Hz. Task: MI vs normal (records whose only diagnostic superclass is NORM). Official stratified folds: 1-8 train (11,622 ECGs, 4,379 MI), 9 validation (1,454), 10 test (1,462, 550 MI). No patient appears in two folds.
- **Model:** a compact 1D CNN (5 conv blocks, global average + max pooling, 64k parameters), CPU-trainable. Conv and linear weights sit on the simulated analog tiles; batch norm, ReLU, pooling and the final bias run in digital periphery.
- **Operating point:** each trained model gets a decision threshold at 90% specificity on the validation fold with ideal weights, the way a device would be configured at the factory. Every simulated chip is then scored with that fixed threshold.
- **Chips:** every severity level is scored on several independent hardware draws ("chips") per model, for 5 training seeds. Bands and intervals are 95% confidence intervals across seeds.

### Hardware non-idealities (all from published models)

| Non-ideality | Model | Source |
|---|---|---|
| Random weight noise | additive Gaussian, std = eta x max\|W\| per layer | standard abstraction in hardware-aware training (Joshi et al., 2020) |
| Few conductance levels | each device of a differential pair holds one of L levels (2L-1 weight levels) | multi-level RRAM / PCM cells |
| Stuck devices | each device stuck at G = g_max (SA1, low-resistance state) or G = 0 (SA0); split 9.04 : 1.75 | fault rates measured on a fabricated 4-Mb RRAM chip (Chen et al., 2015) |
| Phase-change memory over time | conductance-dependent programming noise, power-law drift G(t) = G_prog (t/t0)^-nu with conductance-dependent nu, accumulated 1/f read noise | statistical PCM model of Nandakumar et al. (2019), used in Joshi et al. (2020); coefficients as published in IBM's aihwkit (`PCMLikeNoiseModel`), reimplemented here |
| Global drift compensation (GDC) | one scalar per layer from a one-hot read-out, rescales drifted outputs | Joshi et al. (2020); aihwkit `GlobalDriftCompensation` |

### Fixes compared

1. **Hardware-aware training:** inject Gaussian weight noise (5% or 10% of max\|W\|) in every training forward pass, with and without clipping weights to +-2.5 standard deviations (Joshi et al., 2020).
2. **Redundancy:** program K device pairs per weight and average them.
3. **Per-chip threshold recalibration:** re-pick the 90%-specificity threshold on each chip using labelled validation ECGs.
4. **On-chip batch-norm recalibration (label-free):** re-estimate batch-norm statistics on each chip from 1,024 unlabeled ECGs. Batch norm lives in digital periphery, so this needs no reprogramming and no labels, and it could be repeated in the field as the chip drifts.

## Results

All tables: test fold, mean over 5 seeds x 6 simulated chips. Cells read **AUROC / false alarms per 100 normal ECGs / missed MIs per 100 MI patients**, at the factory threshold. Full numbers with 95% confidence intervals and the 5th-percentile chip are in [`results/ptb-xl/summary.csv`](results/ptb-xl/summary.csv).

### 1. Baseline on ideal (digital) weights

| Training | AUROC | Sensitivity | Specificity | F1 | ECE |
|---|---:|---:|---:|---:|---:|
| Standard training | 0.975 [0.974, 0.977] | 93.1 [92.6, 93.7]% | 91.2 [90.3, 92.1]% | 0.897 [0.888, 0.905] | 0.033 [0.031, 0.034] |
| Noise-aware (5%) + clipping | 0.977 [0.976, 0.978] | 93.1 [92.9, 93.3]% | 91.3 [90.8, 91.9]% | 0.897 [0.893, 0.902] | 0.029 [0.026, 0.033] |
| Noise-aware (10%), no clipping | 0.975 [0.974, 0.976] | 92.8 [91.8, 93.7]% | 91.3 [90.9, 91.8]% | 0.896 [0.889, 0.902] | 0.046 [0.038, 0.053] |
| Noise-aware (10%) + clipping | 0.976 [0.975, 0.976] | 92.9 [92.0, 93.7]% | 91.7 [91.1, 92.2]% | 0.899 [0.891, 0.906] | 0.033 [0.028, 0.039] |

Hardware-aware training costs nothing on ideal hardware. Split: 11,622 training, 1,454 validation and 1,462 test ECGs (550 MI in the test fold).

### 2. Phase-change memory over time

![PCM drift](figures/pcm_drift.png)

Without drift compensation:

| PCM, time since programming (no drift compensation) | Standard training | Noise-aware (5%) + clipping | Noise-aware (10%), no clipping | Noise-aware (10%) + clipping |
|---|---:|---:|---:|---:|
| 1 s | 0.974 / 11 / 6 | 0.976 / 10 / 6 | 0.974 / 11 / 6 | 0.975 / 10 / 7 |
| 1 hour | 0.969 / 27 / 4 | 0.970 / 36 / 2 | 0.967 / 62 / 1 | 0.969 / 38 / 2 |
| 1 day | 0.957 / 75 / 0 | 0.959 / 88 / 0 | 0.955 / 100 / 0 | 0.959 / 93 / 0 |
| 1 month | 0.940 / 100 / 0 | 0.945 / 100 / 0 | 0.944 / 100 / 0 | 0.947 / 100 / 0 |
| 1 year | 0.925 / 100 / 0 | 0.933 / 100 / 0 | 0.932 / 100 / 0 | 0.936 / 100 / 0 |
| 10 years | 0.904 / 100 / 0 | 0.918 / 100 / 0 | 0.922 / 100 / 0 | 0.926 / 100 / 0 |

With global drift compensation:

| PCM, time since programming (with drift compensation) | Standard training | Noise-aware (5%) + clipping | Noise-aware (10%), no clipping | Noise-aware (10%) + clipping |
|---|---:|---:|---:|---:|
| 1 s | 0.974 / 11 / 7 | 0.976 / 10 / 7 | 0.974 / 10 / 7 | 0.975 / 9 / 7 |
| 1 hour | 0.974 / 12 / 6 | 0.976 / 10 / 7 | 0.974 / 10 / 7 | 0.975 / 9 / 7 |
| 1 day | 0.973 / 13 / 6 | 0.976 / 10 / 7 | 0.974 / 11 / 7 | 0.975 / 10 / 7 |
| 1 month | 0.973 / 12 / 7 | 0.975 / 10 / 7 | 0.974 / 10 / 8 | 0.975 / 10 / 7 |
| 1 year | 0.973 / 14 / 6 | 0.975 / 12 / 6 | 0.974 / 12 / 7 | 0.975 / 11 / 7 |
| 10 years | 0.972 / 13 / 8 | 0.975 / 10 / 7 | 0.974 / 10 / 8 | 0.975 / 10 / 8 |

As the fixed threshold flags more ECGs, missed MIs fall to zero: the chip is not getting better, it is calling everyone sick.

### 3. Random weight noise, few levels, stuck devices

![AUROC under each fault](figures/sweeps_auroc.png)

Random weight noise (std as % of the largest weight):

| Weight noise (std / max weight) | Standard training | Noise-aware (5%) + clipping | Noise-aware (10%), no clipping | Noise-aware (10%) + clipping |
|---|---:|---:|---:|---:|
| 1% | 0.975 / 9 / 7 | 0.976 / 9 / 7 | 0.975 / 9 / 7 | 0.976 / 9 / 7 |
| 2% | 0.975 / 10 / 7 | 0.976 / 9 / 7 | 0.975 / 9 / 7 | 0.976 / 9 / 7 |
| 3% | 0.975 / 11 / 6 | 0.976 / 9 / 6 | 0.974 / 10 / 7 | 0.975 / 9 / 7 |
| 5% | 0.972 / 13 / 7 | 0.976 / 10 / 7 | 0.974 / 11 / 7 | 0.975 / 9 / 7 |
| 7.5% | 0.968 / 19 / 6 | 0.975 / 11 / 7 | 0.972 / 15 / 6 | 0.974 / 11 / 7 |
| 10% | 0.962 / 33 / 4 | 0.972 / 14 / 7 | 0.969 / 19 / 6 | 0.973 / 12 / 7 |
| 15% | 0.933 / 71 / 2 | 0.967 / 26 / 5 | 0.960 / 42 / 4 | 0.970 / 21 / 6 |
| 20% | 0.873 / 79 / 4 | 0.961 / 31 / 5 | 0.940 / 71 / 2 | 0.965 / 27 / 6 |

Conductance levels per device:

| Levels per device | Standard training | Noise-aware (5%) + clipping | Noise-aware (10%), no clipping | Noise-aware (10%) + clipping |
|---|---:|---:|---:|---:|
| 2 levels | 0.544 / 77 / 25 | 0.907 / 100 / 0 | 0.450 / 100 / 0 | 0.928 / 100 / 0 |
| 3 levels | 0.917 / 91 / 0 | 0.970 / 22 / 6 | 0.961 / 41 / 2 | 0.972 / 16 / 6 |
| 4 levels | 0.965 / 23 / 9 | 0.974 / 13 / 6 | 0.970 / 11 / 9 | 0.973 / 13 / 5 |
| 6 levels | 0.971 / 21 / 4 | 0.975 / 8 / 8 | 0.974 / 11 / 8 | 0.975 / 10 / 8 |
| 8 levels | 0.974 / 9 / 9 | 0.976 / 10 / 6 | 0.974 / 10 / 7 | 0.975 / 9 / 7 |
| 16 levels | 0.975 / 9 / 7 | 0.976 / 8 / 7 | 0.975 / 10 / 7 | 0.975 / 9 / 6 |
| 32 levels | 0.975 / 8 / 7 | 0.977 / 9 / 7 | 0.975 / 8 / 8 | 0.976 / 8 / 7 |

Stuck devices:

| Stuck devices | Standard training | Noise-aware (5%) + clipping | Noise-aware (10%), no clipping | Noise-aware (10%) + clipping |
|---|---:|---:|---:|---:|
| 0.1% | 0.974 / 13 / 6 | 0.976 / 10 / 7 | 0.974 / 11 / 7 | 0.975 / 9 / 7 |
| 0.5% | 0.967 / 20 / 7 | 0.975 / 11 / 7 | 0.972 / 15 / 6 | 0.974 / 11 / 7 |
| 1% | 0.951 / 42 / 7 | 0.971 / 16 / 8 | 0.965 / 26 / 6 | 0.972 / 14 / 7 |
| 2% | 0.917 / 79 / 2 | 0.966 / 32 / 4 | 0.955 / 60 / 2 | 0.968 / 26 / 4 |
| 5% | 0.761 / 87 / 6 | 0.941 / 62 / 3 | 0.891 / 95 / 1 | 0.954 / 49 / 4 |
| 10% | 0.600 / 89 / 11 | 0.860 / 94 / 1 | 0.676 / 98 / 2 | 0.904 / 89 / 1 |
| 15% | 0.587 / 92 / 7 | 0.775 / 93 / 3 | 0.627 / 99 / 1 | 0.828 / 97 / 0 |

The split between devices stuck at full conductance (SA1) and at zero (SA0) comes from a fabricated 4-Mb RRAM chip (Chen et al., 2015). That paper is paywalled, so the 9.04% SA1 and 1.75% SA0 figures used here are taken from two later papers that quote it (Ning et al., 2020; Xiang et al., 2024). To show how much the conclusion depends on that split, the same sweep with the split reversed (mostly stuck at zero):

| Stuck devices, split reversed (mostly stuck at zero) | Standard training | Noise-aware (5%) + clipping | Noise-aware (10%), no clipping | Noise-aware (10%) + clipping |
|---|---:|---:|---:|---:|
| 0.1% | 0.975 / 9 / 7 | 0.976 / 9 / 7 | 0.975 / 9 / 7 | 0.976 / 9 / 7 |
| 0.5% | 0.973 / 11 / 7 | 0.976 / 10 / 7 | 0.974 / 10 / 8 | 0.975 / 9 / 7 |
| 1% | 0.972 / 14 / 6 | 0.975 / 10 / 7 | 0.973 / 12 / 6 | 0.975 / 10 / 7 |
| 2% | 0.968 / 20 / 5 | 0.974 / 14 / 6 | 0.972 / 17 / 6 | 0.974 / 12 / 6 |
| 5% | 0.945 / 43 / 6 | 0.969 / 21 / 6 | 0.963 / 34 / 4 | 0.970 / 19 / 6 |
| 10% | 0.896 / 83 / 3 | 0.957 / 54 / 2 | 0.946 / 84 / 1 | 0.962 / 46 / 3 |
| 15% | 0.811 / 87 / 5 | 0.936 / 71 / 3 | 0.908 / 97 / 0 | 0.947 / 66 / 3 |

Faults that pin devices at full conductance are far more damaging than faults that switch them off: with 5% stuck, the standard model keeps AUROC 0.945 when the split is reversed, against 0.761 with the published split. Noise-aware training with clipping helps in both cases.

### 4. Fixing the operating point: recalibration

![Fixed vs recalibrated threshold](figures/operating_point.png)

Weight noise and stuck devices push outputs toward "MI", so with a fixed threshold sensitivity rises and specificity collapses. Re-picking the threshold on each chip restores 90% specificity, and the damage then shows up honestly as lost sensitivity. The label-free batch-norm recalibration (on unlabeled validation-fold ECGs, which the model never trained on) gets part of the way without needing labels. At 20% weight noise it gives the noise-aware model 89% specificity and 90% sensitivity, close to a labelled recalibration, but the standard model only 80% and 83%.

### 5. Redundancy

![Redundancy](figures/redundancy.png)

| PCM at 1 year, device pairs per weight | Standard training | Noise-aware (5%) + clipping | Noise-aware (10%), no clipping | Noise-aware (10%) + clipping |
|---|---:|---:|---:|---:|
| x1 | 0.972 / 15 / 6 | 0.975 / 12 / 6 | 0.974 / 12 / 7 | 0.975 / 11 / 6 |
| x2 | 0.974 / 10 / 7 | 0.976 / 9 / 7 | 0.974 / 9 / 8 | 0.975 / 9 / 7 |
| x4 | 0.975 / 11 / 6 | 0.976 / 10 / 6 | 0.975 / 10 / 7 | 0.976 / 10 / 6 |
| x8 | 0.975 / 9 / 7 | 0.976 / 9 / 7 | 0.975 / 9 / 7 | 0.976 / 9 / 7 |

## Limitations and where it breaks

- **Simulation, not silicon.** The PCM model is a published statistical fit to measured devices. Real chips add effects not modelled here: IR drop along lines, ADC and DAC quantization, temperature-dependent drift, and spatially correlated faults. Only weights are non-ideal; activations and periphery are exact.
- **One task, one dataset, one architecture.** MI vs strictly normal ECGs is easier than screening against every other cardiac condition, and PTB-XL comes from one hospital system. A 64k-parameter CNN fits in one analog tile per layer; larger models spread over many tiles behave differently.
- **Batch norm stays digital.** The label-free fix relies on it. Designs that fold batch norm into the analog weights lose that option.
- **Recalibration uses PTB-XL's validation fold.** These ECGs are held out from training but come from the same hospital system; a deployed device would recalibrate on its wearer's own recordings, which may differ. An earlier version of this study calibrated on training-fold ECGs, which flattered the batch-norm fix on its own; all results here use held-out ECGs.
- **The stuck-device split is taken from papers that quote the original measurement**, not from the paywalled original. Section 3 shows the result with the split reversed.
- **Not a medical device.** Nothing here is validated for clinical use.

## Try it in one click

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PriyankaCreates/tin-man/blob/main/notebooks/demo.ipynb)

[`notebooks/demo.ipynb`](notebooks/demo.ipynb) runs on Colab's free CPU runtime in a few minutes. It downloads only PTB-XL's validation and test folds (about 4,400 ECGs), loads two pretrained models from [`pretrained/`](pretrained/) (standard training, and noise-aware training with clipping), puts them on a simulated PCM chip for ten years with and without each fix, and sweeps stuck devices.

## Reproduce

```bash
pip install -r requirements.txt   # or requirements-lock.txt for the exact versions used
make test                         # 15 unit tests, about 10 s
make data                         # PTB-XL 1.0.3, 100 Hz records (~0.5 GB), checksummed
make train                        # 4 recipes x 5 seeds, CPU only
make sweeps                       # every model on every simulated chip
make figures                      # tables, key numbers and charts
make paper                        # research note PDF (needs pandoc + LibreOffice)
```

`make all` runs the whole pipeline (a few hours on a 4-core laptop CPU). `make synthetic` is a one-minute end-to-end dry run on synthetic ECGs, with no download. Data comes from PhysioNet's open-data mirror (`physionet-open` on AWS) and every file is checked against the dataset's SHA-256 list.

## Repo layout

```
src/analogheart/
  data.py         PTB-XL loading, MI vs normal labels, official folds, synthetic stand-in
  models.py       compact 1D CNN with noise-injection and clipping hooks
  hardware.py     weight non-idealities (noise, levels, stuck-at, PCM drift + GDC, redundancy), BN recalibration
  train.py        training recipes
  evaluation.py   AUROC, operating point, missed MIs, false alarms, calibration, CIs
  summary.py      chips -> seeds -> mean and 95% CI
  plots.py        charts
scripts/          download, train, sweep, figures, headline
results/ptb-xl/   every table above as .md and .csv, key_numbers.json, raw chip-level results
figures/          charts
paper/            research note (Markdown and PDF)
notebooks/        one-click Colab demo
pretrained/       two trained models (seed 0) used by the demo
tests/            unit tests for the hardware models, metrics, labels and training
```

## References

- Wagner, P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 7, 154.
- Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215-e220.
- Strodthoff, N. et al. (2021). Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE Journal of Biomedical and Health Informatics* 25(5), 1519-1528.
- Joshi, V. et al. (2020). Accurate deep neural network inference using computational phase-change memory. *Nature Communications* 11, 2473.
- Nandakumar, S. R. et al. (2019). Phase-change memory models for deep learning training and inference. *IEEE ICECS 2019*.
- Rasch, M. J. et al. (2023). Hardware-aware training for large-scale and diverse deep learning inference workloads using in-memory computing-based accelerators. *Nature Communications* 14. doi:10.1038/s41467-023-40770-4.
- Ning, X. et al. (2020). FTT-NAS: Discovering fault-tolerant convolutional neural architecture. arXiv:2003.10375. Quotes the RRAM stuck-at split of Chen et al. (2015).
- Xiang, M. et al. (2024). Drop-Connect as a fault-tolerance approach for RRAM-based deep neural network accelerators. arXiv:2404.15498. Quotes the same split.
- Chen, C.-Y. et al. (2015). RRAM defect modeling and failure analysis based on March test and a novel squeeze-search scheme. *IEEE Transactions on Computers* 64(1), 180-190.
- IBM Analog Hardware Acceleration Kit (aihwkit), Apache-2.0: source of the published PCM noise coefficients reimplemented in `hardware.py`.

## License

Code: MIT. PTB-XL is distributed by PhysioNet under the Creative Commons Attribution 4.0 license and is not included in this repo.
