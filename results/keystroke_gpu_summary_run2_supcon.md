## GPU usage during keystroke training

Recorded with `nvidia-smi` every few seconds; idle time before and after training trimmed.

| Metric | Value |
|---|---|
| GPU | NVIDIA L4 |
| Active duration | 1.7 min (21 samples) |
| GPU utilization | average 42 %, peak 72 % |
| GPU memory used (peak) | 902 MiB of 23,034 MiB |
| Power draw | average 52.5 W, peak 59.4 W |
| Energy used (approx.) | 1.5 Wh |
| Max temperature | 70 °C |
| Epochs run | 50 (best: epoch 47, validation EER 9.48%) |
| Training time (sum of epochs) | 1.7 min |
