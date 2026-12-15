# CLASSIFICATION RESULTS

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
