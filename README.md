# GI-ION paper companion

This package accompanies *Geophysics-informed invertible operator networks for solving Bayesian geophysical inversion problems*. It includes two pretrained CPU inference demos, the scripts and inputs to redraw Figure 10, and the original 2D notebooks and source.

## Install

Use Python 3.11 in a virtual environment. Install CPU PyTorch first, then the pinned Python dependencies.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Run

```bash
python run.py
```

| Command | Example | Outputs |
| --- | --- | --- |
| `python run.py surface-wave` | Run the published v1.0.0 surface-wave checkpoint on one fixed observation and generate 512 posterior samples. | `outputs/surface_wave/` contains a posterior plot, a numerical summary, and the verification metrics. |
| `python run.py mt1d` | Load one trained GI-ION checkpoint and generate 16,384 posterior samples for the three-layer MT example in Figure 10. | `outputs/mt1d/` contains the samples, summary metrics, and a plot of resistivity and frequency responses. |
| `python run.py figure10` | Regenerate the paper's Fig. 10 for the three-layer magnetotelluric example from the archived inversion results and numerical references. | `outputs/figure10/` contains the figure as PDF and PNG. |

`python run.py` runs all three commands. To keep a second run, choose a new output root with `--output-dir`.

For surface-wave inversion, `Verification: PASS` means the posterior mean, standard deviation, and MSE match the published single-case reference to an absolute tolerance of `1e-7`. The 1D MT demo uses the trained Maxwell-loss checkpoint for seed 71311, the frozen noisy observation and the saved observation projection. It draws directly from the conditional sampler with equal weights. Figure 10 combines the archived GI-ION and Standard INN draws with the quadrature and MCMC references. Its replay checks their alignment before plotting.

## Original 2D examples

The [Gaussian random-field](GI_ION_master/GI-INO/2D_inverse/Gaussian_Fields) and [seismic-slice](GI_ION_master/GI-INO/2D_inverse/Slide) notebooks retain their layout and source files from the v1.0.0 release. They use the original notebook workflow and require the data, checkpoints and dependencies referenced by those notebooks. The one-command examples above are self-contained once their dependencies are installed.

## Sources

The surface-wave model and fixture come from the [v1.0.0 reproducibility release](https://github.com/ProfGuan/Geophysics-informed-invertible-operator-networks/releases/tag/v1.0.0-reproducibility) and its [verification archive](https://doi.org/10.5281/zenodo.21122156). The MT assets are for the single synthetic model displayed in Figure 10.

The software is distributed under the [MIT License](LICENSE).
