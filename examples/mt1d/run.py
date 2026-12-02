"""Sample one frozen three-layer MT observation with the trained GI-ION branch."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from ..figure10 import physics
from ..figure10.replay_inputs import load_arrays, read_observation
from .network import InvertibleBranch


matplotlib.use("Agg")
from matplotlib import pyplot as plt


EXAMPLE = Path(__file__).resolve().parent
ROOT = EXAMPLE.parents[1]
TRAINING_SEED = 71311
DRAW_SEED = TRAINING_SEED + 80_000
DRAW_COUNT = 16_384
BATCH_SIZE = 1024
RANK = 8


@torch.inference_mode()
def sample(observed, data):
    arrays = load_arrays(data / "observation_projection.npz", {
        "projection": (RANK, 32), "surface_base": (32,),
        "coefficient_mean": (RANK,), "coefficient_scale": (RANK,),
    })
    if np.any(arrays["coefficient_scale"] <= 0):
        raise ValueError("Projection scaling must be positive.")
    coefficients = arrays["projection"] @ (observed - arrays["surface_base"])
    condition = torch.as_tensor(
        (coefficients - arrays["coefficient_mean"]) / arrays["coefficient_scale"],
        dtype=torch.float32,
    )
    checkpoint = torch.load(data / "giion_mt1d.pt", map_location="cpu", weights_only=True)
    if checkpoint["seed"] != TRAINING_SEED or checkpoint["rank"] != RANK:
        raise ValueError("Unexpected trained GI-ION MT checkpoint.")
    branch = InvertibleBranch(RANK + 3, seed=TRAINING_SEED)
    branch.load_state_dict(checkpoint["state"], strict=True)
    branch.eval()
    rng = torch.Generator(device="cpu").manual_seed(DRAW_SEED)
    samples = []
    for _ in range(DRAW_COUNT // BATCH_SIZE):
        latent = torch.randn(BATCH_SIZE, 3, generator=rng)
        reverse_input = torch.cat((latent, condition.expand(BATCH_SIZE, -1)), dim=1)
        model, _ = branch(reverse_input, reverse=True)
        samples.append(model[:, :3].numpy())
    standardized = np.concatenate(samples)
    log_resistivity = physics.standard_model(standardized)
    if log_resistivity.shape != (DRAW_COUNT, 3) or not np.isfinite(log_resistivity).all():
        raise ValueError("Expected finite three-layer conditional samples.")
    return log_resistivity, coefficients, checkpoint["step"]


def observable_curve(log_resistivity):
    frequency = physics.FREQUENCIES
    impedance = physics.impedance(log_resistivity)
    rho = np.abs(impedance) ** 2 / (physics.MU0 * 2 * np.pi * frequency)
    return rho, np.rad2deg(np.angle(impedance))


def plot(output, samples, truth, observed):
    blue, red = "#2461A5", "#BD3436"
    quantiles = (0.05, 0.5, 0.95)
    fig, axes = plt.subplots(1, 3, figsize=(10.35, 3.0), layout="constrained")
    depth = np.array([0, 300, 300, 1000, 1000, 1500])
    lower, middle, upper = np.repeat(10 ** np.quantile(samples, quantiles, axis=0), 2, axis=1)
    profile = axes[0]
    profile.fill_betweenx(depth, lower, upper, color=blue, alpha=0.20, label="90% interval")
    profile.plot(middle, depth, color=blue, label="GI-ION median")
    profile.plot(np.repeat(10 ** truth, 2), depth, color=red, linestyle="--", label="True model")
    profile.set(xscale="log", ylim=(depth[-1], 0),
                xlabel=r"Resistivity ($\Omega\,\mathrm{m}$)", ylabel="Depth (m)")
    profile.legend(frameon=False, fontsize=8)

    obs = observed.reshape(-1, 2)
    observed_curves = (physics.RHO_REF * np.exp(2 * obs[:, 0]), np.rad2deg(obs[:, 1]))
    curves = observable_curve(samples)
    labels = (r"Apparent resistivity ($\Omega\,\mathrm{m}$)", "Impedance phase (degrees)")
    for ax, draws, data, label in zip(axes[1:], curves, observed_curves, labels, strict=True):
        lo, median, hi = np.quantile(draws, quantiles, axis=0)
        ax.fill_between(physics.FREQUENCIES, lo, hi, color=blue, alpha=0.20)
        ax.plot(physics.FREQUENCIES, median, color=blue, label="GI-ION median")
        ax.scatter(physics.FREQUENCIES, data, s=11, color="#242424", label="Noisy observations")
        ax.set(xscale="log", xlabel="Frequency (Hz)", ylabel=label)
    axes[1].set_yscale("log")
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "mt1d")
    args = parser.parse_args()
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error("Output already exists. Choose a new --output-dir.")
    torch.set_num_threads(1)
    data = ROOT / "examples" / "figure10" / "data"
    observation = read_observation(data)
    samples, coefficients, step = sample(observation["observed"], EXAMPLE / "data")
    truth = physics.standard_model(observation["truth"])
    lower, median, upper = np.quantile(samples, (0.05, 0.5, 0.95), axis=0)
    mean = samples.mean(axis=0)
    fit_rmse = float(np.sqrt(np.mean((physics.surface(mean) - observation["observed"]) ** 2)))
    metrics = {
        "case": "Three-layer H-type MT example (Figure 10, Model 1)",
        "checkpoint_step": step,
        "training_seed": TRAINING_SEED,
        "draw_seed": DRAW_SEED,
        "draw_count": len(samples),
        "device": "cpu",
        "parameter": "log10 resistivity in ohm m",
        "posterior_mean": mean.tolist(),
        "posterior_median": median.tolist(),
        "central_90_percent_interval": [lower.tolist(), upper.tolist()],
        "posterior_mean_rmse_to_truth": float(np.sqrt(np.mean((mean - truth) ** 2))),
        "posterior_mean_model_observation_rmse": fit_rmse,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output_dir / "posterior_samples.npz", logrho=samples, truth=truth,
        observed=observation["observed"], conditioning_coefficients=coefficients,
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    plot(args.output_dir / "result.png", samples, truth, observation["observed"])
    print(f"MT inference: {len(samples):,} conditional draws on CPU")


if __name__ == "__main__":
    main()
