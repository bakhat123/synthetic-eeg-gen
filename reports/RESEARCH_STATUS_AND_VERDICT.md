# 1G3D-GAN on NMT — Research findings and verdict

**15 December 2026 · Experiment complete · Hold TUAB pretraining**

Continue the research on NMT. The proposed GAN brought synthetic EEG closer to real EEG on a channel-band feature measure and achieved the highest mean classifier AUROC. Real-only training still led on both required measures, balanced accuracy and macro-F1. The clearest next experiment is to balance the gradients from the three discriminators.

## 1. What was completed

The [progress tracker](../progress.json) records completion of discovery, audit, preprocessing, smoke tests, both GAN runs, generation, signal evaluation, classification, repeats, verification and reporting. All 12 classifier evaluations covered all 185 official test recordings. Balanced accuracy and macro-F1 were independently recomputed from saved predictions.

| Run detail | Result |
|---|---:|
| Hardware | NVIDIA RTX A6000 |
| Conda environment | geneeg |
| Baseline GAN | 166,932 steps in 90 minutes |
| 1G3D-GAN | 110,550 steps in 120 minutes |
| Classifier training and validation | 14 minutes 32 seconds |
| Total training and validation | About 3 hours 44 minutes |
| Generated windows | 17,424 |
| Classifier runs | 4 conditions × 3 seeds |
| Main plots | 21 |

Project directory — `/storage/0/hira/experiment/`

Dataset directory — `/storage/0/hira/eeg/Datasets/nmt_dataset/nmt_scalp_eeg_dataset/`

## 2. What the dataset revealed

Of 2,417 recordings, 2,002 were normal and 415 abnormal. Normal recordings accounted for 82.8%, making balanced accuracy especially useful. Both label files agreed with the current directory assignments, including 30 historical corrections. No duplicate EDF signal payloads were found.

| Split | Recordings used | Four-second windows |
|---|---:|---:|
| Training | 1,896 | 60,259 |
| Validation | 335 | 10,629 |
| Official evaluation | 185 | 5,875 |

Recording 0000654 lasted 3.69 seconds and could not supply a training window. The official evaluation set retained all 95 normal and 90 abnormal recordings. Windows from a recording stayed together. The EDF patient field was identical across records, so overlap between subjects across splits cannot be ruled out.

Each window contains 21 channels × 400 samples. The pipeline calibrated EDF values to microvolts, clipped at ±500 µV, resampled from 200 to 100 Hz with anti-aliasing, and selected up to 32 central, nonoverlapping windows. Only training data determined the channel means and standard deviations. Amplitudes were unusually small. Sampled readings agreed with MNE, but the original device calibration remains unverified.

**Label limitation.** An abnormal recording can contain normal-looking windows. A generated window conditioned on an abnormal label has no verified event or seizure annotation.

## 3. What the architecture tested

The question was whether local waveform, sequential and global feedback together produce more useful synthetic EEG than a CNN alone. Both GANs used the same conditional generator, 128 noise dimensions, a class embedding, progressive upsampling and residual convolutions.

| Component | Role | Parameters |
|---|---|---:|
| Generator | Produce 21-channel waveforms | 439,605 |
| CNN | Local morphology | 279,905 |
| LSTM | Temporal dependencies | 57,121 |
| Transformer | Global relationships | 317,729 |
| Baseline GAN | Generator and CNN | 719,510 |
| 1G3D-GAN | Generator and all critics | 1,094,360 |
| Classifier | Recording-level screening from window scores | 35,169 |

The baseline reached 110,500 steps in about half the time required by 1G3D. Final models had different training durations and update counts. [Matched training traces](../outputs/comparisons/matched.csv) provide additional comparisons at common elapsed time and step count.

## 4. The Transformer dominated generator updates

The objective was **L_G = L_CNN + 0.5 L_LSTM + 0.5 L_Transformer**. Fixed loss weights produced very different gradient magnitudes.

| Critic | Median raw gradient norm in final tenth | After weighting |
|---|---:|---:|
| CNN | 2.55 | 2.55 |
| LSTM | 3.54 | 1.77 |
| Transformer | 74.62 | 37.31 |

The weighted Transformer norm was about 14.6 times the CNN norm and 21.1 times the LSTM norm. These magnitudes do not capture gradient directions. The median combined norm before clipping was 37.43 against a clipping limit of 5. Clipping limits the overall update while leaving the relative imbalance unresolved.

Both runs finished with finite logged values. The baseline CNN went through a temporary gradient trough before recovering. In 1G3D, LSTM hinge loss stayed near 2 late in training. The evidence warrants checking whether each critic supplies useful feedback independently.

![Generator gradient norms over training](../outputs/plots/generator_gradient_balance.png)

## 5. Did synthetic EEG improve?

**Yes on some measures, with a substantial gap to real EEG.** Lower Fréchet distances indicate closer distributions of log-band powers across channels. Two disjoint real window samples provide a reference. They may include windows from the same recordings.

| Class | Real vs real | Baseline GAN | 1G3D | Reduction vs baseline |
|---|---:|---:|---:|---:|
| Normal | 3.12 | 75.58 | 38.78 | About 49% |
| Abnormal | 3.87 | 71.56 | 56.04 | About 22% |

### Abnormal EEG band power in µV²

| Band | Real | Baseline | 1G3D |
|---|---:|---:|---:|
| Delta | 0.1256 | 0.1278 | 0.1077 |
| Theta | 0.0371 | 0.0372 | 0.0368 |
| Alpha | 0.0102 | 0.0194 | 0.0105 |
| Beta | 0.0050 | 0.0044 | 0.0030 |
| Gamma | 0.0001 | 0.0001 | 0.0001 |

Alpha power was particularly close for 1G3D. Beta power was low. Gamma values round to the same number at this precision. The full [fidelity table](../outputs/comparisons/fidelity.csv) preserves the differences.

![Abnormal EEG power spectra](../outputs/plots/psd_comparison.png)

### Abnormal EEG temporal and spatial characteristics

| Metric | Real | Baseline | 1G3D |
|---|---:|---:|---:|
| Standard deviation in µV | 0.4233 | 0.4463 | 0.3981 |
| Lag-1 autocorrelation | 0.9549 | 0.9474 | 0.9584 |
| Lag-10 autocorrelation | −0.0460 | 0.0240 | −0.0497 |
| Spectral slope | −3.6032 | −3.5312 | −3.4937 |
| Channel correlation error | 0 | 0.0457 | 0.0641 |

Short-lag temporal similarity improved, while channel correlation error increased. We cannot attribute the changes to an individual critic without ablation tests.

![Real and 1G3D waveforms](../outputs/plots/real_vs_1g3d_eeg.png)

![Real and baseline waveforms](../outputs/plots/real_vs_baseline_eeg.png)

## 6. Memorization and diversity

No generated window exactly matched any of the 60,259 training windows. There were no exact repeats within each generated array. These checks cannot exclude transformed or partial copying.

| Median normalized RMS distance | Real reference | Baseline | 1G3D |
|---|---:|---:|---:|
| Normal nearest neighbor | 0.5296 | 0.4300 | 0.5308 |
| Abnormal nearest neighbor | 0.9495 | 0.9496 | 0.9030 |
| Normal within-class pairs | 0.9197 | 0.6293 | 0.7410 |
| Abnormal within-class pairs | 1.6074 | 1.2714 | 1.2179 |

The nearest-neighbor analysis used 512 queries per class and source. Larger within-class pair distances indicate greater diversity on this measure. The proposed model improved normal diversity relative to baseline, but abnormal diversity was about 24% below real EEG. That shortfall matters because the classifier received extra abnormal windows.

![Nearest-neighbor distances](../outputs/plots/nearest_neighbor_comparison.png)

## 7. Classification results

Each augmented condition added 4,356 abnormal windows to the same real training data. E4 repeated real windows to control for the benefit of extra examples. The classifier averaged window probabilities per recording. Validation results determined model selection and thresholds.

| Three-seed mean | E1 Real only | E2 Baseline GAN | E3 1G3D | E4 Oversampling |
|---|---:|---:|---:|---:|
| Balanced accuracy | **83.68%** | 82.79% | 83.03% | 83.29% |
| Macro-F1 | **83.59%** | 82.70% | 82.96% | 83.21% |
| AUROC | 0.9098 | 0.9152 | **0.9212** | 0.9117 |
| Sensitivity | **86.67%** | 85.93% | 81.85% | 85.19% |
| Specificity | 80.70% | 79.65% | **84.21%** | 81.40% |
| Precision | 81.09% | 80.03% | **83.45%** | 81.68% |
| Accuracy | **83.60%** | 82.70% | 83.06% | 83.24% |

### Balanced accuracy by classifier seed

| Seed | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|
| 42 | 84.30% | 82.75% | 80.26% | **84.74%** |
| 43 | 84.50% | 81.75% | **86.05%** | 83.36% |
| 44 | 82.25% | **83.86%** | 82.78% | 81.78% |
| Standard deviation in percentage points | 1.25 | 1.05 | 2.90 | 1.48 |

![Balanced accuracy and macro-F1 across classifier seeds](../outputs/plots/classifier_seeds.png)

E3 had the best individual run and the largest variability. Its higher average AUROC indicates better ranking on average. At the selected thresholds it detected fewer abnormal recordings than E1 and correctly rejected more normal recordings. In the primary run it detected 63 of 90 abnormal recordings, compared with 75 for E1.

The repeats shared the same split, test set and generated samples. Each GAN was trained once. These results describe classifier variation and do not establish statistical significance or robustness across GAN initializations.

## 8. Why fidelity gains may not have transferred

Five hypotheses merit controlled tests. The experiment measured the imbalance and diversity shortfall directly, but it did not establish their causal effect on classification.

1. Transformer gradients may have limited the benefit of complementary critics.
2. Recording-level labels may obscure which windows contain abnormalities.
3. Lower abnormal diversity may add redundant examples.
4. Positive loss weighting combined with extra abnormal windows may change the effective class balance.
5. Thresholds calibrated on 49 abnormal validation recordings may vary across seeds.

## 9. Decision

| Required criterion | Verdict | Basis |
|---|---|---|
| Stable training | INCONCLUSIVE | Finite training, pronounced gradient imbalance and weak LSTM separation |
| Signal fidelity and copying | INCONCLUSIVE | Better feature distances, reduced diversity, substantial remaining real-data gap and no exact copies |
| E3 matches or exceeds E1 and E2 on both required scores | FAIL | E3 trailed E1 by 0.65 percentage points in mean balanced accuracy and 0.63 points in macro-F1 |

**No-go for TUAB pretraining in the current configuration. Continue controlled NMT research.** The proposed architecture slightly exceeded the baseline GAN on both required means. It did not demonstrate a consistent advantage over real-only training or simple oversampling.

## 10. Recommended next experiments

1. **Balance gradients.** Compare fixed weights against adaptive weights based on per-critic gradient norms. Track individual norms, gradient directions, clipping frequency and diversity.
2. **Isolate each critic.** Compare CNN alone, CNN + LSTM, CNN + Transformer, fixed-weight 1G3D and adaptive 1G3D at matched update counts. Report wall time too.
3. **Vary the augmentation dose.** Test 10%, 25%, 50% and 100% of the real abnormal count against matched oversampling. Test class weighting separately.
4. **Evaluate EEG-specific losses individually.** Candidates include spectral consistency, channel correlation, autocorrelation, diversity regularization and feature matching.
5. **Repeat GAN training independently.** Vary GAN initialization as well as classifier seeds. Use grouped training predictions to assess threshold variability.
6. **Reserve independent confirmation.** The official test results have been inspected. Use training and validation data for development, seek verified subject identifiers and source calibration, and lock the next protocol before evaluating an independent cohort.

## 11. Thesis and mid-defense interpretation

This supports a feasibility study. A defensible conclusion is that three-critic feedback improved channel-band feature similarity over the single-critic baseline and produced the highest mean AUROC. Gradient imbalance, lower abnormal diversity and inconsistent classifier gains motivate further optimization. Architectural novelty requires a separate literature review.

## 12. Supporting material

- [Complete technical report](FINAL_EXPERIMENT_REPORT.md)
- [Mid-defense summary](MID_DEFENSE_SUMMARY.md)
- [Dataset audit](DATASET_AUDIT.md) and [preprocessing](PREPROCESSING_REPORT.md)
- [Architecture and diagram](ARCHITECTURE.md)
- [Baseline training](BASELINE_GAN_RESULTS.md) and [three-critic training](1G3D_GAN_RESULTS.md)
- [Signal analysis](SIGNAL_FIDELITY_REPORT.md)
- [Classification report](CLASSIFICATION_RESULTS.md) and [all seed results](../outputs/comparisons/all_seeds.csv)
- [Formal decision](GO_NO_GO_DECISION.md)
- [Plots](../outputs/plots/) and [checkpoints](../checkpoints/)
