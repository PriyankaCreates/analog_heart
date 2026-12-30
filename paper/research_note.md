---
title: "Tin Man: How Heart-Attack Detection from ECG Breaks on Imperfect In-Memory Hardware"
subtitle: "Research note"
author:
  - |
    Priyanka Banik\
    Birla Institute of Technology and Science, Pilani\
    <https://github.com/PriyankaCreates/tin-man>
date: "29 December 2026"
abstract: |
  Analog in-memory computing could run always-on ECG models at very low power, but it stores weights as imprecise, drifting device conductances. I train a compact 1D CNN to detect myocardial infarction (MI) from 12-lead ECGs in PTB-XL (1,462-ECG test fold, AUROC 0.975 on ideal weights) and score it on simulated hardware built from published device models: Gaussian weight noise, few conductance levels, stuck devices, and a measured phase-change memory (PCM) model with programming noise, conductance drift and read noise. Across 4 training recipes, 5 seeds and 6 simulated chips per fault level, the ranking of ECGs is far more robust than the decision threshold. On PCM without drift compensation, AUROC falls only to 0.957 after a day, while false alarms at the factory threshold rise from 9 to 75 per 100 normal ECGs; after a month every normal ECG is flagged. Global drift compensation holds the operating point, and a label-free re-estimation of batch-norm statistics on the chip from held-out ECGs, added on top, restores it to the ideal-weight level even after ten years. Noise-aware training with weight clipping does not reduce accuracy on ideal weights and keeps AUROC at 0.965 under 20% weight noise (standard training: 0.873) and at 0.928 on binary devices (standard: 0.544). Stuck devices are the most damaging fault: at 5% stuck, even per-chip recalibration leaves the standard model catching only 46% of MIs (noise-aware: 86%).
---

# 1. Question

Analog in-memory computing performs the multiply-accumulate of a neural network inside the memory array that stores its weights, avoiding most data movement. Phase-change memory (PCM) and resistive RAM (RRAM) prototypes have reached software-comparable accuracy on image benchmarks with hardware-aware training (Joshi et al., 2020; Rasch et al., 2023). Wearable ECG monitors are an obvious target: the model is small, runs continuously, and the energy budget is tight.

Hardware benchmarks usually report top-1 accuracy. A clinical detector is instead deployed with a single decision threshold, so the relevant quantities are how many heart attacks it misses and how many healthy people it flags. This note asks which of those fails first on imperfect hardware, by how much, and which fixes work without labelled data that a deployed device would not have.

# 2. Data and model

**Data.** PTB-XL 1.0.3 (Wagner et al., 2020): 21,799 ten-second 12-lead ECGs from 18,869 patients, here at 100 Hz. Labels follow the PTB-XL benchmark (Strodthoff et al., 2021): an ECG is MI-positive if any diagnostic statement belongs to the MI superclass, and negative if its only diagnostic superclass is NORM; all other ECGs are excluded. This leaves 14,538 ECGs. The official patient-wise stratified folds give 11,622 training ECGs (folds 1-8, 4,379 MI), 1,454 validation (fold 9) and 1,462 test (fold 10, 550 MI). Each lead is standardised with training statistics.

**Model.** A 64k-parameter 1D CNN: five convolutional blocks (kernel 7, 5, 5, 5, 3; 32 to 128 channels; batch norm, ReLU, max pooling), global average and max pooling, and one linear output. Training uses AdamW with a one-cycle schedule, class-weighted cross-entropy, light amplitude and time-shift augmentation, and early stopping on validation AUROC (at most 20 epochs). The decision threshold is set at 90% specificity on the validation fold with ideal weights, as a device would be configured before shipping.

**Mapping to hardware.** Conv and linear weights are mapped per layer to differential conductance pairs $(G^+, G^-)$ in $[0, g_{\max}]$ with $\max|W|$ mapped to $g_{\max} = 25\,\mu\mathrm{S}$. Batch norm, activations, pooling and the output bias run in exact digital periphery.

# 3. Hardware non-idealities

All models are taken from published work and implemented from scratch with unit tests.

- **Weight noise:** $W + \eta \max|W|\,\epsilon$, with $\epsilon \sim \mathcal{N}(0, 1)$, for $\eta$ from 1% to 20%.
- **Conductance levels:** each device holds one of L evenly spaced levels ($2L-1$ weight levels), $L$ from 2 to 32.
- **Stuck devices:** each device is stuck at $g_{\max}$ (SA1) or 0 (SA0) with total probability $p$ from 0.1% to 15%, split 9.04 : 1.75 as measured on a fabricated 4-Mb RRAM chip (Chen et al., 2015). The original is paywalled; the split is taken from two papers that quote it (Ning et al., 2020; Xiang et al., 2024), and a sensitivity run reverses it.
- **PCM:** the statistical model of Nandakumar et al. (2019) used in Joshi et al. (2020), with the published coefficients as distributed in IBM's aihwkit. Programming noise has a conductance-dependent standard deviation (a quadratic in $G/g_{\max}$); conductance then drifts as $G(t) = G_{\mathrm{prog}}\,(t / 20\,\mathrm{s})^{-\nu}$, with $\nu$ drawn per device around 0.05 to 0.1 depending on conductance; accumulated 1/f read noise grows with $\log t$. Times from 1 s to 10 years after programming are scored, with and without global drift compensation (GDC: one output scale per layer measured with a one-hot read-out, as in Joshi et al., 2020).

Every condition is scored on 6 independent random chips for each of 20 trained models. Means are averaged over chips within a seed; intervals are 95% t-intervals across the 5 seeds; the 5th-percentile chip over all 30 chips is also reported.

# 4. Fixes compared

1. **Noise-aware training:** fresh Gaussian weight noise (5% or 10% of $\max|W|$) in every training forward pass, with gradients on the clean weights; optionally with weights clipped to $\pm 2.5$ standard deviations after each step (Joshi et al., 2020).
2. **Redundancy:** $K$ device pairs per weight, averaged.
3. **Per-chip threshold recalibration:** the 90%-specificity threshold re-picked on each chip with labelled validation ECGs.
4. **On-chip batch-norm recalibration:** batch-norm means and variances re-estimated on each chip from unlabeled ECGs the model never trained on (the validation fold, without labels), with a threshold fixed once at the factory after the same recalibration on ideal weights. It needs no labels and no reprogramming, and could be repeated in the field. (Calibrating on training-fold ECGs instead makes this fix look markedly better on its own; all results here use held-out ECGs.)

# 5. Results

**Ideal weights.** All four recipes reach test AUROC 0.975 to 0.977, about 93% sensitivity at 91% specificity, and expected calibration error of 0.03 to 0.05. Noise-aware training does not reduce performance here.

![Standard model on a simulated PCM chip, PTB-XL test fold (MI vs normal), with the threshold set at 90% specificity on ideal weights. Left: test AUROC. Right: false alarms per 100 normal ECGs at that threshold, against time since programming. Each point averages 5 seeds × 6 simulated chips; bands are 95% confidence intervals across seeds, and dotted lines show ideal digital weights.](../figures/headline.png)

**The operating point fails before the ranking.** On PCM without drift compensation, drift shrinks every conductance by a similar factor. The ranking of ECGs survives this well (AUROC 0.969 after an hour, 0.957 after a day, 0.925 after a year), but the shrunken pre-activations no longer match the batch-norm statistics stored in the digital periphery, and the mean output logit for a normal ECG rises from −5.7 to −2.1 after an hour and −1.1 after a day. False alarms at the factory threshold go from 9 to 27 per 100 normal ECGs after an hour, 75 after a day and 100 after a month. Missed MIs fall to zero at the same time, which reflects the inflated alarm rate rather than better detection. Hardware-aware training does not help here: the noise-aware model alarms on 93 of 100 normal ECGs after a day.

**Drift compensation and batch-norm recalibration.** With GDC, the standard model stays at AUROC 0.973 and 14 false alarms per 100 after a year (13 after ten years); the noise-aware model with clipping at 0.975 and 11. Adding batch-norm recalibration on held-out ECGs brings the standard model to 91% specificity and 92% sensitivity after ten years, the same as on ideal weights (91% and 93%). Batch-norm recalibration alone, without GDC, slows the drift but does not stop it (83% specificity after a year, 81% after ten), probably in part because the last, linear layer has no batch norm after it, so its drift is left uncorrected.

![Test AUROC under each non-ideality for the four training recipes. Each point averages 5 seeds × 6 simulated chips; bands are 95% confidence intervals across seeds, and dotted lines show ideal digital weights.](../figures/sweeps_auroc.png)

**Static faults.** Under weight noise, few levels and stuck devices, noise-aware training with clipping is the most robust recipe throughout. At 20% weight noise it keeps AUROC 0.965 against 0.873 for standard training, and its unluckiest chip in 20 reaches 0.961 against 0.782. With 5% stuck devices: 0.954 against 0.761 (worst chip in 20: 0.944 against 0.640); at 10%, 0.904 against 0.600. Stuck devices hurt most because about 84% of them sit at full conductance, turning small weights into the largest ones in the layer: with the split reversed (mostly stuck at zero), the standard model keeps AUROC 0.945 at 5% stuck, against 0.761. With binary devices (2 levels): 0.928 against 0.544. Clipping matters most for few-level devices: the same 10% noise training without clipping reaches only 0.45 on binary devices, because a few outlier weights set $\max|W|$ and leave most weights rounding to zero.

**Operating point under static faults.** Noise again biases outputs toward MI, so at the factory threshold specificity collapses (standard model at 20% noise: 21%; with only 1% stuck devices: 58%). Both recalibrations restore about 90% specificity, and then the damage appears as missed MIs: with 5% stuck devices the recalibrated standard model catches 46% of MIs and the noise-aware model 86%, against 93% on ideal weights. Batch-norm recalibration, without labels, gives 73% and 89% at 72% and 88% specificity.

**Redundancy.** After a year of PCM drift with GDC, averaging 2, 4 or 8 device pairs per weight moves false alarms for the standard model from 15 to 10, 11 and 9 per 100, at 2 to 8 times the array area.

# 6. Limitations

This is a simulation. The PCM model is a statistical fit to measured devices, but IR drop, ADC and DAC quantization, temperature-dependent drift and spatially correlated faults are not modelled, and activations are exact. Only one task (MI vs strictly normal, easier than screening against all other diagnoses), one dataset from one hospital system and one small architecture are studied; a larger model spread over many tiles would behave differently. The label-free fix depends on batch norm staying in digital periphery, and here it calibrates on PTB-XL's held-out validation ECGs rather than on a wearer's own recordings. The stuck-device split comes from papers quoting the original measurement. Nothing here is a validated medical device.

# 7. Conclusion

For a clinical detector on analog hardware, AUROC alone is a misleading summary: it changes little while the fixed decision threshold drifts until almost every ECG is flagged. These experiments suggest four practical steps: (1) never run PCM without drift compensation, and add the label-free batch-norm recalibration on top, (2) train with weight noise and clipping, which has no cost on ideal hardware and gives large margins against noise, few-level devices and stuck cells, (3) treat stuck devices as the limiting fault and screen or repair arrays above about 2%, and (4) recalibrate per chip, ideally with the label-free batch-norm step, and report sensitivity at a fixed specificity on the worst chips, not just the average.

# References

Chen, C.-Y. et al. (2015). RRAM defect modeling and failure analysis based on March test and a novel squeeze-search scheme. *IEEE Transactions on Computers* 64(1), 180-190.

Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215-e220.

Joshi, V. et al. (2020). Accurate deep neural network inference using computational phase-change memory. *Nature Communications* 11, 2473.

Nandakumar, S. R. et al. (2019). Phase-change memory models for deep learning training and inference. *IEEE ICECS 2019*.

Ning, X. et al. (2020). FTT-NAS: Discovering fault-tolerant convolutional neural architecture. arXiv:2003.10375.

Rasch, M. J. et al. (2023). Hardware-aware training for large-scale and diverse deep learning inference workloads using in-memory computing-based accelerators. *Nature Communications* 14.

Strodthoff, N. et al. (2021). Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE Journal of Biomedical and Health Informatics* 25(5), 1519-1528.

Xiang, M. et al. (2024). Drop-Connect as a fault-tolerance approach for RRAM-based deep neural network accelerators. arXiv:2404.15498.

Wagner, P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 7, 154.
