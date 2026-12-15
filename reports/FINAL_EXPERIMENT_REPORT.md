# NMT feasibility experiment

## Does three-critic EEG augmentation improve abnormal recording detection?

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

## What changed in the generated signals?

For normal and abnormal recordings respectively, log-band Fréchet distances decreased from 75.58 and 71.56 with the baseline to 38.78 and 56.04 with 1G3D. Two disjoint random groups of real training windows gave 3.12 and 3.87. This reference uses 512 windows per group and can include the same recordings. The 1G3D spectral distances were 0.068 and 0.092 compared with approximately 0.030 for each real reference. Abnormal alpha power was closer to real with 1G3D, while beta power was low and correlation error increased from 0.046 to 0.064. Abnormal lag-one autocorrelation was 0.958 versus 0.955 real.

Median normalized pair distances for 1G3D were 0.741 and 1.218 versus 0.920 and 1.607 real. Median nearest distances were 0.531 and 0.903 versus 0.530 and 0.950 real. SHA256 checks of 17,424 generated windows found no exact matches among 60,259 cached training windows. Partial or transformed copying remains possible.

The baseline had a temporary gradient trough around steps 40,000–60,000. In the separate 256-window checkpoint study its normal spectral distance rose to 0.243 at 50,000 and recovered to 0.082 by completion. The three-critic value was 0.074 at 50,000 and 0.065 at completion. See outputs/comparisons/trajectory.csv. Final weights were used throughout. The baseline reached 110,500 updates in about half the time of 1G3D. Equal-time and equal-step diagnostics compare training traces, not separately trained classifiers.

## Execution notes

Model training and classifier validation took 13,472.5 seconds in aggregate. Memory figures measure peak allocated tensors. GPU utilization snapshots cover the whole device at checkpoint times. An isolated integration test briefly shared the GPU during the baseline run. Initial development tests caught the memmap size, reference interval and short-fixture problems described in README.md. Both full GAN runs completed without a numerical abort. The primary tables below use seed 42. The final section covers repeats with seeds 43 and 44. No evaluation labels were used for calibration or model selection.

# FINAL EXPERIMENT REPORT

# Discovery
Verified /storage/0/hira with 1,156,916 files recursively indexed before implementation (logs/inventory). Original dataset at /storage/0/hira/eeg/Datasets/nmt_dataset/nmt_scalp_eeg_dataset (14 GB on disk), Labels.csv, path_label_ref.csv and {normal,abnormal}/{train,eval}. Excluded balanced and reduced derivatives.
GenEEG at /storage/0/hira/Test/GenEEG documents Python ≥3.10 and run_siena_experiment.py. No active training executable to trace. Selected /home/ali/.anaconda/anaconda3/envs/geneeg from Conda list by name and verified imports and CUDA addition. No dependency changes. RTX A6000 initially 48,437 MiB free, 0% utilization, driver 570.144, i7-10700, 46 GiB RAM (40 available), 186 GB disk free.
NMT reference /storage/0/hira/work/eeg_pre-diagnostic_screening, FIXES.md and code/CNN/config.py (60 s start cut, 800 clip, 100 Hz and 6000 samples). Existing code/CNN/model/deep_seed_20170632_final.pt and shallow_seed_20170630_final.pt are for a different input protocol. Separate exploratory work/testing/eeg_pre-diagnostic_screening/gan_1g3d excluded. No external weights loaded.

3.10.22 (main, Oct 29 2026, 20:33:25) [GCC 14.3.0]
torch 2.7.1+cu118
numpy 2.2.6
scipy 1.15.3
mne 1.12.1
pandas 2.3.3
sklearn 1.7.2
matplotlib 3.10.9
tqdm 4.70.1
yaml 6.0.4
tensorboard 2.21.0
11.8 tensor([2.], device='cuda:0')


# NMT audit
2417 recordings, 415 abnormal. Both CSV mappings and directory assignments agree including the historical 30 corrections. No missing files, invalid sizes or identical SHA256 signal payloads. EDF patient field has 1 distinct values. No verified subject keys. Recording split with stratified 15% validation and official eval held out. Subject leakage remains possible.
All headers show 200 Hz and µV with ordered channels FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ PZ CZ A1 A2.

```
                  size     min  median     max
split      label                              
test       0        95   16.00   672.0  1654.0
           1        90  304.00   696.5  1620.0
train      0      1621    3.69   695.0  6748.0
           1       276   10.00   774.5  4538.0
validation 0       286   56.00   702.5  1335.0
           1        49   44.00   707.0  1992.0
```

Estimated cache 2.599 GB plus metadata. Audit seconds 103.69.


# Preprocessing

Central nonoverlapping four-second windows, up to 32 per recording. EDF digital calibration to µV then ±500 µV clipping, SciPy polyphase FIR decimation by two. No additional filtering. Reject nonfinite windows or any channel SD ≤ 1e-5 µV. Train-only channel statistics stored in stats.npz.

train windows by label {0: 51548, 1: 8711}, rejected recordings [654], missing windows 445.

validation windows by label {0: 9084, 1: 1545}, rejected recordings [], missing windows 91.

test windows by label {0: 2995, 1: 2880}, rejected recordings [], missing windows 45.

Elapsed 87.4 s
The available original data supports recording-level normal/abnormal classification. EDF physical ranges are narrow. Channel SDs are approximately 0.197–0.377 µV on the training partition. These are header-calibrated values confirmed against MNE, without conjectural rescaling. Device calibration before EDF export cannot be verified here. The dataset's stated reference was retained without re-referencing. Centering reserves up to 60 seconds per edge (10% for short recordings) with filter context. Recording 0000654 lasts 3.69 seconds and supplies no complete window.


# Conditional generation

Can local waveform, recurrent and global attention feedback jointly improve abnormal EEG augmentation? The baseline retains the CNN path only. Both use the same initialization seed, alternating class labels, uniform within-class sampling with replacement and independent Adam optimizers.

```mermaid
flowchart LR
 Z[128 noise + 16 label] --> P[Linear to 64 x 25]
 P --> U[Four linear upsampling and residual blocks]
 U --> G[Conv to 21 x 400]
 G --> X[Real or synthetic + label channels]
 R[Real EEG] --> X
 X --> C[Four strided CNN layers]
 X --> L[40 patches to LSTM]
 X --> T[40 patches + learned position to Transformer]
 C --> S[Mean pool and separate scalar heads]
 L --> S
 T --> S
```

For each conditional critic, minimize E[max(0,1−D(x,y)) + max(0,1+D(G(z,y),y))]. Generator terms are gᵢ = −E[Dᵢ(G(z,y),y)]. Baseline minimizes gCNN. Proposed minimizes gCNN + 0.5 gLSTM + 0.5 gTransformer. Spectral normalization on critic convolutions and score heads, global gradient clipping at 5 on every network, BF16 generator autocast where supported and FP32 critics. The logs measure unweighted individual generator gradient norms before clipping. Effective epochs count draws divided by real training windows.

Classifier uses a stride-two convolution, two 32-channel residual blocks separated by average pooling, batch normalization, SiLU, temporal averaging and a binary logit. Identical Adam (0.001), batch 128, positive BCE weight fixed to the original training window class ratio. Select by validation recording AUROC with six epochs patience. Average sigmoid probabilities per recording, then maximize validation sensitivity + specificity − 1 among finite ROC thresholds. E4 adds as many randomly resampled real abnormal examples as E2 and E3 add generated examples.


0000036.edf MNE agreement
0002415.edf MNE agreement
CNN 1.9962072372436523 0.3728484809398651
LSTM 1.9942669868469238 1.3412251472473145
Transformer 1.8788833618164062 5.357614517211914
PASS 12 recording-level evaluations, 185 recordings each, independently recomputed BA and macro-F1, model files present, plots readable, finite signal metrics.
PASS discovery, EDF, split, scaling, CUDA, gradients, checkpoint, synthesis and recording evaluation
train 60259 1896
validation 10629 335
test 5875 185
Integration passed including three-critic restart from step 36, signal metrics and one epoch per classifier on validation only. See logs/integration.log. Development fixes documented in README.


# BASELINE GAN RESULTS

{'Generator': 439605, 'CNN': 279905}

Final checkpoint statistics

```
      step    seconds    epochs   peak_MB                                params  batch   amp util
49  166932  5400.0371  177.2955  137.8289  {'Generator': 439605, 'CNN': 279905}     64  True  2 %
```

Last 10% of logged steps

```
           count       mean       std        min        25%        50%        75%        max
CNN_D      167.0     1.9052    0.0300     1.8229     1.8845     1.9060     1.9262     1.9876
CNN_G      167.0     0.3294    0.2240    -0.1643     0.1963     0.3238     0.4363     0.9981
CNN_real   167.0    -0.2136    0.2303    -0.8042    -0.3583    -0.2306    -0.0367     0.4305
CNN_fake   167.0    -0.3105    0.2340    -0.9333    -0.4675    -0.3206    -0.1223     0.2469
CNN_grad   167.0    19.4722    3.5925    11.4229    16.8284    19.3711    21.8541    30.8105
CNN_Dgrad  167.0    18.8808    4.1089     9.8305    15.7920    18.4652    21.1800    33.5956
seconds    167.0  5135.5077  151.9816  4873.3943  5003.3662  5132.9492  5267.9535  5398.6400
G          167.0     0.3294    0.2240    -0.1643     0.1963     0.3238     0.4363     0.9981
grad       167.0    19.4722    3.5925    11.4229    16.8284    19.3711    21.8541    30.8105
sd         167.0     1.1794    0.1038     0.9873     1.1131     1.1634     1.2356     1.4949
diversity  167.0     0.6525    0.1265     0.4018     0.5632     0.6350     0.7374     0.9906
peak       167.0    25.7324    7.0216    13.4375    21.3125    24.2500    28.3750    56.2500
batch      167.0    64.0000    0.0000    64.0000    64.0000    64.0000    64.0000    64.0000
```



# 1G3D GAN RESULTS

{'Generator': 439605, 'CNN': 279905, 'LSTM': 57121, 'Transformer': 317729}

Final checkpoint statistics

```
      step    seconds    epochs   peak_MB                                                                      params  batch   amp util
64  110550  7200.0184  117.4132  211.8344  {'Generator': 439605, 'CNN': 279905, 'LSTM': 57121, 'Transformer': 317729}     64  True  7 %
```

Last 10% of logged steps

```
                   count       mean       std        min        25%        50%        75%        max
CNN_D              110.0     1.7438    0.0805     1.4829     1.6946     1.7484     1.8033     1.9031
CNN_G              110.0     0.5562    0.2578    -0.1781     0.4006     0.5920     0.7470     1.2103
CNN_real           110.0    -0.2203    0.2443    -0.7928    -0.3853    -0.2096    -0.0781     0.4017
CNN_fake           110.0    -0.5647    0.2360    -1.0874    -0.7272    -0.5651    -0.3909     0.0655
CNN_grad           110.0     2.5664    0.2249     2.0653     2.4194     2.5465     2.7104     3.3376
CNN_Dgrad          110.0     1.9958    1.2215     0.9124     1.2406     1.5832     2.3461     8.2028
LSTM_D             110.0     1.9493    0.0515     1.8257     1.9196     1.9510     1.9806     2.0855
LSTM_G             110.0     0.0662    0.2621    -0.4958    -0.1145     0.0525     0.2432     0.6874
LSTM_real          110.0     0.0237    0.2539    -0.5768    -0.1554     0.0424     0.2234     0.5371
LSTM_fake          110.0    -0.0279    0.2543    -0.6250    -0.2099    -0.0209     0.1706     0.5174
LSTM_grad          110.0     5.7819   13.4167     1.4972     2.6581     3.5358     5.1483   139.6970
LSTM_Dgrad         110.0    11.4746   19.8515     2.9282     6.1550     8.0044    11.1297   199.3439
Transformer_D      110.0     0.8244    0.2203     0.2969     0.6830     0.8020     0.9590     1.4442
Transformer_G      110.0     1.1145    0.3360     0.2376     0.8522     1.0933     1.3049     1.8747
Transformer_real   110.0     0.8884    0.3165    -0.2495     0.7575     0.9017     1.0801     1.7094
Transformer_fake   110.0    -1.0046    0.3690    -2.2288    -1.2213    -0.9458    -0.7655    -0.3594
Transformer_grad   110.0    81.2680   34.7612    29.2084    56.5572    74.6223   102.1986   218.9861
Transformer_Dgrad  110.0    96.9161   73.6782     5.6778    43.9631    78.8289   135.1790   343.7484
seconds            110.0  6840.7576  211.7559  6482.8043  6655.4042  6842.3332  7025.2660  7195.7595
G                  110.0     1.1466    0.3309     0.2176     0.9378     1.1464     1.3728     2.1973
grad               110.0    41.3696   17.9469    15.2034    28.6091    37.4342    52.1819   110.2313
sd                 110.0     1.1422    0.0462     1.0263     1.1084     1.1412     1.1778     1.2390
diversity          110.0     0.6669    0.0906     0.4294     0.6069     0.6772     0.7316     0.8696
peak               110.0    22.8233    4.9400    14.3125    19.6250    22.2500    24.8438    41.7500
batch              110.0    64.0000    0.0000    64.0000    64.0000    64.0000    64.0000    64.0000
```


## Configuration
{'root': '/storage/0/hira/eeg/Datasets/nmt_dataset/nmt_scalp_eeg_dataset', 'seed': 42, 'seconds': {'audit': 1800, 'cache': 3600, 'baseline': 5400, 'triple': 7200, 'fidelity': 2700, 'classification': 5400}, 'windows': 32, 'overlap': 0, 'clip': 500, 'batch': 64, 'latent': 128, 'embedding': 16, 'width': 64, 'hidden': 64, 'patch': 10, 'dim': 128, 'heads': 4, 'layers': 2, 'ff': 256, 'lr': 0.0002, 'betas': [0.0, 0.9], 'ratio': 0.5, 'epochs': 30, 'patience': 6}


```
      model   steps    seconds    epochs        MB  median_gpu_percent
0  baseline  166932  5400.0371  177.2955  137.8289                30.0
1    triple  110550  7200.0184  117.4132  211.8344                12.0
```

Shared CNN measures over last 50 observations at common step and wall time. Generator objectives have different scales.

```
     match     model  end_step  end_seconds   CNN_D   CNN_G      sd  diversity
0     step  baseline    110500    3583.4754  1.9377  0.1946  1.1700     0.6406
1     step    triple    110500    7195.7595  1.7531  0.5149  1.1549     0.6773
2  seconds  baseline    166900    5398.6400  1.9077  0.3175  1.1767     0.6735
3  seconds    triple     83000    5393.9349  1.7415  0.5944  1.1277     0.6446
```


## Signal fidelity
512 queries per class and source. EEG amplitudes in µV after one inverse transform. Welch 200 points, half overlap, 100 Hz. JS is Jensen-Shannon distance on normalized PSD, FD uses log channel-band powers. Autocorrelations at 1, 10, 50 and 100 samples. Pair and nearest values are median normalized RMS distances against random pairs and remaining same-class training windows respectively. Real query windows excluded from references. Duplicate counts cover exact repeats within each analyzed array. Distance checks cannot exclude memorization. Plots of spectra, waveforms, bands and correlations show the abnormal class.

```
                   0          1          2         3          4          5
label              0          0          0         1          1          1
model           real   baseline     triple      real   baseline     triple
mean             0.0  -0.000033   0.000135       0.0   0.000086   0.000422
std         0.265919   0.254967    0.25622  0.423328   0.446335   0.398082
p2p         1.186254   1.185888   1.263184  1.968862   2.222617   2.061031
rms         0.265919   0.254967    0.25622  0.423328   0.446335   0.398082
slope      -3.020793  -3.193399  -3.220596 -3.603158  -3.531151  -3.493682
JS               0.0   0.067878   0.068166       0.0   0.096445   0.091992
corr_mae         0.0   0.067408   0.054063       0.0   0.045742   0.064099
FD         -0.000001  75.582034  38.781282 -0.000001  71.562184  56.038185
pair        0.919711   0.629328   0.740978  1.607375   1.271369   1.217924
nearest     0.529637   0.429982   0.530755  0.949477   0.949597   0.903015
minimum     0.218496   0.293623   0.223094  0.102492   0.296048    0.22865
duplicates         0          0          0         0          0          0
ac1         0.939253   0.941657   0.948127   0.95485   0.947386   0.958436
ac10        0.043772   0.049748   0.028319 -0.046003   0.023982   -0.04965
ac50        0.008972   0.025966   0.003598 -0.035282   0.008927  -0.094335
ac100       0.003936  -0.017701  -0.047093  0.036133   0.001673  -0.000327
delta       0.048123   0.045639   0.046067   0.12565    0.12778    0.10772
theta       0.014316   0.014536   0.013155  0.037054   0.037176   0.036822
alpha       0.006277   0.005992   0.006168  0.010211   0.019434   0.010504
beta        0.003209   0.002459   0.001859   0.00497   0.004356   0.003031
gamma       0.000127   0.000043   0.000051  0.000141   0.000053   0.000059
rel_delta   0.455872   0.471057   0.455465  0.551519   0.565185   0.527904
rel_theta   0.235928   0.219988   0.223709  0.262194     0.2362   0.278214
rel_alpha   0.193156   0.211746   0.211748  0.115641   0.144644   0.140684
rel_beta    0.110299   0.095691   0.105765   0.06818   0.053064    0.05205
rel_gamma   0.004745   0.001519   0.003314  0.002467   0.000908   0.001148
```


## Classification
E1 real only, E2 baseline addition, E3 three-critic addition, E4 random oversampling. Matrix rows true, columns predicted, normal first. Classifier parameters 35169

```
        BA      F1  recall  specificity   AUROC  precision  accuracy   seconds   extra  threshold  validation_auc  epoch
E1  0.8430  0.8431  0.8333       0.8526  0.9166     0.8427    0.8432   91.7170     0.0     0.4217          0.8915   11.0
E2  0.8275  0.8270  0.8444       0.8105  0.9094     0.8085    0.8270   80.3412  4356.0     0.3051          0.9071    9.0
E3  0.8026  0.8024  0.7000       0.9053  0.9177     0.8750    0.8054  100.4121  4356.0     0.5814          0.9071   13.0
E4  0.8474  0.8479  0.8000       0.8947  0.9305     0.8780    0.8486   58.7537  4356.0     0.5312          0.9037    6.0
```



```
                  matrix
E1  [[81, 14], [15, 75]]
E2  [[77, 18], [14, 76]]
E3   [[86, 9], [27, 63]]
E4  [[85, 10], [18, 72]]
```

One seed per GAN. Weak recording labels do not validate individual events. See README.md. Run bash scripts/run_experiment.sh from the project directory.

## Classifier repeats
One GAN seed and one recording split. Three paired classifier seeds share synthetic samples. Scores use all 185 official evaluation recordings. Variation across these seeds does not measure GAN or population uncertainty.

Means

```
               BA      F1  recall  specificity   AUROC  precision  accuracy
condition                                                                  
E1         0.8368  0.8359  0.8667       0.8070  0.9098     0.8109    0.8360
E2         0.8279  0.8270  0.8593       0.7965  0.9152     0.8003    0.8270
E3         0.8303  0.8296  0.8185       0.8421  0.9212     0.8345    0.8306
E4         0.8329  0.8321  0.8519       0.8140  0.9117     0.8168    0.8324
```

Sample standard deviations

```
               BA      F1  recall  specificity   AUROC  precision  accuracy
condition                                                                  
E1         0.0125  0.0124  0.0401       0.0399  0.0101     0.0276    0.0125
E2         0.0105  0.0109  0.0128       0.0243  0.0082     0.0177    0.0108
E3         0.0290  0.0286  0.1050       0.0557  0.0065     0.0371    0.0272
E4         0.0148  0.0160  0.0449       0.0717  0.0183     0.0543    0.0162
```

Individual runs

```
    seed condition      BA      F1   AUROC   seconds                matrix
0     42        E1  0.8430  0.8431  0.9166   91.7170  [[81, 14], [15, 75]]
1     42        E2  0.8275  0.8270  0.9094   80.3412  [[77, 18], [14, 76]]
2     42        E3  0.8026  0.8024  0.9177  100.4121   [[86, 9], [27, 63]]
3     42        E4  0.8474  0.8479  0.9305   58.7537  [[85, 10], [18, 72]]
4     43        E1  0.8450  0.8429  0.9146   87.1964   [[74, 21], [8, 82]]
5     43        E2  0.8175  0.8161  0.9118   63.2946  [[73, 22], [12, 78]]
6     43        E3  0.8605  0.8594  0.9288   67.3547   [[78, 17], [9, 81]]
7     43        E4  0.8336  0.8324  0.9105   76.6156  [[75, 20], [11, 79]]
8     44        E1  0.8225  0.8216  0.8981   47.5981  [[75, 20], [13, 77]]
9     44        E2  0.8386  0.8378  0.9246   42.5665  [[77, 18], [12, 78]]
10    44        E3  0.8278  0.8270  0.9173   80.6307  [[76, 19], [13, 77]]
11    44        E4  0.8178  0.8160  0.8939   75.9344  [[72, 23], [11, 79]]
```

Total classifier training and validation time 872.4 seconds. Thresholds and validation scores in outputs/comparisons/all_seeds.csv.
