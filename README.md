# FlowSR (flowGen_simulation)

Lightweight generative deep learning (`cVAE` and `U-Net`) in PyTorch for 4x spatial super-resolution of 2D fluid dynamics fields, with predictive uncertainty quantification and physical structure evaluation.

## First Benchmark Results (Synthetic 2D Navier-Stokes, 4x)

Evaluated on `data/synthetic_kolmogorov.h5` (64x64 high-resolution targets downsampled 4x to 16x16):

| Model | RMSE | Rel L2 | PSNR (dB) | SSIM | Vort Corr | Enstrophy RelErr | Spec Rel L2 | PICP (95%) | MPIW | Spread-Err Corr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bicubic Baseline | 0.0625 | 0.0618 | 40.19 | 0.986 | 0.979 | 0.0057 | 0.0130 | - | - | - |
| Lightweight U-Net | 0.0375 | 0.0368 | 44.64 | 0.995 | 0.991 | 0.0055 | 0.0025 | - | - | - |
| cVAE Baseline | 0.0371 | 0.0365 | 44.71 | 0.995 | 0.991 | 0.0078 | 0.0021 | 0.394 | 0.023 | 0.356 |
| cVAE + Physics/Spectral | 0.0714 | 0.0710 | 39.03 | 0.982 | 0.977 | 0.0058 | 0.0356 | 0.027 | 0.003 | 0.185 |

### Conclusions from first Test
- **Accuracy & Fine-Scale Detail:** Both `Lightweight U-Net` and `cVAE Baseline` outperform standard bicubic interpolation, cutting reconstruction error (`RMSE`) by ~40% (`0.0371–0.0375` vs. `0.0625`), improving `PSNR` by `+4.5 dB`, and reducing energy-spectrum error (`Spec Rel L2`) by ~5–6× (`0.0021–0.0025` vs. `0.0130`). This shows both models recover small-scale turbulent structures effectively.
- **Meaningful (but Overconfident) Uncertainty:** `cVAE Baseline` matches U-Net's accuracy while also estimating where its predictions are uncertain—higher predicted uncertainty genuinely corresponds to larger actual errors (spread–error correlation of `0.356`). However, its 95% confidence intervals are still too narrow (`MPIW = 0.023`), capturing the true value only `39.4%` of the time (`PICP = 0.394`) instead of the target `95%`.
- **Physics Penalties Need Re-weighting:** `cVAE + Physics/Spectral` preserved global rotational energy well (`0.0058`), but at the cost of worse pixel accuracy (`RMSE = 0.0714`) and collapsed uncertainty (`MPIW = 0.003`). The combined vorticity, divergence, spectral, and gradient weights (`0.1 / 0.05 / 0.05 / 0.05`) currently overpower the main L1 reconstruction loss and need to be tuned down.