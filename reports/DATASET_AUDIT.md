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
