# Does three-critic EEG augmentation improve abnormal recording detection?

**No-go for TUAB.** Real-only training led on both required mean scores. Three-critic augmentation had the highest mean AUROC.

| Training set | Balanced accuracy | Macro-F1 | AUROC |
|---|---:|---:|---:|
| E1 Real NMT | 83.68% | 83.59% | 0.9098 |
| E2 + CNN GAN | 82.79% | 82.70% | 0.9152 |
| E3 + 1G3D | 83.03% | 82.96% | 0.9212 |
| E4 + random oversampling | 83.29% | 83.21% | 0.9117 |

One generator received local CNN, sequential LSTM and global Transformer feedback. Both GANs completed training on NMT. The primary seed and two classifier repeats used the same GANs and all 185 official evaluation recordings. Each augmentation added 4,356 abnormal windows. One training recording was too short. Subject identity could not be verified.

Abnormal log-band Fréchet distance improved from 71.56 to 56.04, still far above the real-reference 3.87. No exact training copies appeared. Attention gradients dominated. Next test gradient balancing and independent GAN seeds.

![Classifier repeats](../outputs/plots/classifier_seeds.png)

![Welch spectra](../outputs/plots/psd_comparison.png)
