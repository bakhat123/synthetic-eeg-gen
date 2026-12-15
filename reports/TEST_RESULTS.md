0000036.edf MNE agreement
0002415.edf MNE agreement
CNN 1.9962072372436523 0.3728484809398651
LSTM 1.9942669868469238 1.3412251472473145
Transformer 1.8788833618164062 5.357614517211914
PASS discovery, EDF, split, scaling, CUDA, gradients, checkpoint, synthesis and recording evaluation
train 60259 1896
validation 10629 335
test 5875 185
Integration passed including three-critic restart from step 36, signal metrics and one epoch per classifier on validation only. See logs/integration.log. Development fixes documented in README.
PASS 12 recording-level evaluations, 185 recordings each, independently recomputed BA and macro-F1, model files present, plots readable, finite signal metrics.
