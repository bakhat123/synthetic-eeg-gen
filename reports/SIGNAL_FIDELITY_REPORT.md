# SIGNAL FIDELITY REPORT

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


## What changed in the generated signals?

For normal and abnormal recordings respectively, log-band Fréchet distances decreased from 75.58 and 71.56 with the baseline to 38.78 and 56.04 with 1G3D. Two disjoint random groups of real training windows gave 3.12 and 3.87. This reference uses 512 windows per group and can include the same recordings. The 1G3D spectral distances were 0.068 and 0.092 compared with approximately 0.030 for each real reference. Abnormal alpha power was closer to real with 1G3D, while beta power was low and correlation error increased from 0.046 to 0.064. Abnormal lag-one autocorrelation was 0.958 versus 0.955 real.

Median normalized pair distances for 1G3D were 0.741 and 1.218 versus 0.920 and 1.607 real. Median nearest distances were 0.531 and 0.903 versus 0.530 and 0.950 real. SHA256 checks of 17,424 generated windows found no exact matches among 60,259 cached training windows. Partial or transformed copying remains possible.

The baseline had a temporary gradient trough around steps 40,000–60,000. In the separate 256-window checkpoint study its normal spectral distance rose to 0.243 at 50,000 and recovered to 0.082 by completion. The three-critic value was 0.074 at 50,000 and 0.065 at completion. See outputs/comparisons/trajectory.csv. Final weights were used throughout. The baseline reached 110,500 updates in about half the time of 1G3D. Equal-time and equal-step diagnostics compare training traces, not separately trained classifiers.

