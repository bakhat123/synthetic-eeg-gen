## What changed in the generated signals?

For normal and abnormal recordings respectively, log-band Fréchet distances decreased from 75.58 and 71.56 with the baseline to 38.78 and 56.04 with 1G3D. Two disjoint random groups of real training windows gave 3.12 and 3.87. This reference uses 512 windows per group and can include the same recordings. The 1G3D spectral distances were 0.068 and 0.092 compared with approximately 0.030 for each real reference. Abnormal alpha power was closer to real with 1G3D, while beta power was low and correlation error increased from 0.046 to 0.064. Abnormal lag-one autocorrelation was 0.958 versus 0.955 real.

Median normalized pair distances for 1G3D were 0.741 and 1.218 versus 0.920 and 1.607 real. Median nearest distances were 0.531 and 0.903 versus 0.530 and 0.950 real. SHA256 checks of 17,424 generated windows found no exact matches among 60,259 cached training windows. Partial or transformed copying remains possible.

The baseline had a temporary gradient trough around steps 40,000–60,000. In the separate 256-window checkpoint study its normal spectral distance rose to 0.243 at 50,000 and recovered to 0.082 by completion. The three-critic value was 0.074 at 50,000 and 0.065 at completion. See outputs/comparisons/trajectory.csv. Final weights were used throughout. The baseline reached 110,500 updates in about half the time of 1G3D. Equal-time and equal-step diagnostics compare training traces, not separately trained classifiers.

## Execution notes

Model training and classifier validation took 13,472.5 seconds in aggregate. Memory figures measure peak allocated tensors. GPU utilization snapshots cover the whole device at checkpoint times. An isolated integration test briefly shared the GPU during the baseline run. Initial development tests caught the memmap size, reference interval and short-fixture problems described in README.md. Both full GAN runs completed without a numerical abort. The primary tables below use seed 42. The final section covers repeats with seeds 43 and 44. No evaluation labels were used for calibration or model selection.
