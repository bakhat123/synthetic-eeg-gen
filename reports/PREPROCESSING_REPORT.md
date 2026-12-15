# Preprocessing

Central nonoverlapping four-second windows, up to 32 per recording. EDF digital calibration to µV then ±500 µV clipping, SciPy polyphase FIR decimation by two. No additional filtering. Reject nonfinite windows or any channel SD ≤ 1e-5 µV. Train-only channel statistics stored in stats.npz.

train windows by label {0: 51548, 1: 8711}, rejected recordings [654], missing windows 445.

validation windows by label {0: 9084, 1: 1545}, rejected recordings [], missing windows 91.

test windows by label {0: 2995, 1: 2880}, rejected recordings [], missing windows 45.

Elapsed 87.4 s
The available original data supports recording-level normal/abnormal classification. EDF physical ranges are narrow. Channel SDs are approximately 0.197–0.377 µV on the training partition. These are header-calibrated values confirmed against MNE, without conjectural rescaling. Device calibration before EDF export cannot be verified here. The dataset's stated reference was retained without re-referencing. Centering reserves up to 60 seconds per edge (10% for short recordings) with filter context. Recording 0000654 lasts 3.69 seconds and supplies no complete window.
