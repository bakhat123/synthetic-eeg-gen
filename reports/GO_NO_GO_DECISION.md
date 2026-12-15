# NO-GO for TUAB pretraining

| Criterion | Decision | Evidence |
|---|---|---|
| Training stability | INCONCLUSIVE | Training completed with finite losses and varied outputs. The final tenth had median unweighted generator gradient norms of 2.55 CNN, 3.54 LSTM and 74.62 Transformer. Even at half weight, attention dominated. The median combined norm of 37.43 exceeded the clipping limit of 5. LSTM hinge loss stayed near 2. |
| Signal fidelity and copying | INCONCLUSIVE | Broad spectral shape and short-lag correlations were close. Feature distances remained large relative to real-to-real comparisons and synthetic diversity was lower. No exact training copies were detected. |
| E3 matches or beats E1 and E2 on both required scores | FAIL | E3 trailed E1 in the primary run and by 0.65 percentage points in mean balanced accuracy and 0.63 points in mean macro-F1. It narrowly exceeded E2 on average. |

E3 had the highest mean AUROC (0.9212). Its validation-selected thresholds yielded higher mean specificity than E1 (84.21% versus 80.70%) and lower sensitivity (81.85% versus 86.67%). E3 balanced accuracy ranged from 80.26% to 86.05%. It beat both comparators on both scores only for seed 43. These descriptive comparisons use a shared test set, one split and one pair of GANs. They do not establish statistical significance.

## Controlled follow-up

1. Repeat GAN initialization seeds on NMT. Compare the fixed weights with per-critic gradient normalization and a CNN + LSTM ablation at matched steps. Monitor attention gradients and diversity before choosing a stopping rule.
2. Compare synthetic ratios 0.25 and 0.50 against equal-count oversampling, holding positive loss weighting fixed. Separately test removing that weighting. Weak recording labels and reduced diversity could limit the utility of extra windows.
3. Assess threshold variability using grouped out-of-fold training predictions. Lock thresholds before independent confirmation. Obtain verified subject IDs and source calibration. Retain an independent confirmation cohort because these official evaluation results have been inspected.
