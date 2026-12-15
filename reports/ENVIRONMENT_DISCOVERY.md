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
