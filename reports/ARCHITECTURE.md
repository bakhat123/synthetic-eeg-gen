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
