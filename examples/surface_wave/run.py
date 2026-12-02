"""Run the published GI-ION v1.0.0 checkpoint on its held-out surface-wave case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from FrEIA.framework import InputNode, Node, OutputNode, ReversibleGraphNet
from FrEIA.modules import GLOWCouplingBlock, PermuteRandom
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXAMPLE = Path(__file__).resolve().parent
ASSETS = EXAMPLE / "assets"
DEFAULT_OUTPUT = EXAMPLE.parents[1] / "outputs" / "surface_wave"
UPPER = np.array([0.63, 0.79, 0.88, 0.95, 1.05, 1.2, 1.28, 1.36, 1.36, 1.4], dtype=np.float32)
LOWER = np.array([0.33, 0.43, 0.48, 0.51, 0.55, 0.6, 0.58, 0.56, 0.56, 0.6], dtype=np.float32)
MODEL_DIM = 10
OBS_DIM = 14
LATENT_DIM = 22
SEED = 20260702
SAMPLE_COUNT = 512
SOURCE_ROW = 100000
TOLERANCE = 1e-7


def coupling_subnet(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, 256), nn.ReLU(), nn.Linear(256, outputs))


def build_model() -> ReversibleGraphNet:
    nodes = [InputNode(LATENT_DIM + OBS_DIM, name="input")]
    for index in range(4):
        nodes.append(Node(
            nodes[-1].out0, GLOWCouplingBlock,
            {"subnet_constructor": coupling_subnet, "clamp": 4.0}, name=f"coupling_{index}",
        ))
        nodes.append(Node(nodes[-1].out0, PermuteRandom, {"seed": index}, name=f"permute_{index}"))
    nodes.append(OutputNode([nodes[-1].out0], name="output"))
    model = ReversibleGraphNet(nodes, verbose=False)
    # Consume the initialization draws used by the original CPU verification.
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.copy_(0.001 * torch.randn(parameter.shape))
    checkpoint = torch.load(ASSETS / "GI-INO_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["net"])
    return model.eval()


def physical_velocities(normalized: np.ndarray) -> np.ndarray:
    return (normalized * (UPPER - LOWER) / 4.0 + (UPPER + LOWER) / 2.0).astype(np.float32)


def draw_posterior(model: ReversibleGraphNet, observation: np.ndarray) -> np.ndarray:
    repeated = torch.from_numpy(np.tile(observation, (SAMPLE_COUNT, 1)))
    with torch.no_grad():
        noisy_observations = repeated + 1e-2 * torch.randn(SAMPLE_COUNT, OBS_DIM)
        latent = torch.randn(SAMPLE_COUNT, LATENT_DIM)
        inferred = model(torch.cat((latent, noisy_observations), dim=1), rev=True)[0]
    return physical_velocities(inferred[:, :MODEL_DIM].numpy())


def save_figure(output: Path, true_model: np.ndarray, mean: np.ndarray, std: np.ndarray) -> None:
    layers = np.arange(1, MODEL_DIM + 1)
    fig, axes = plt.subplots(figsize=(6, 4))
    axes.plot(layers, true_model, marker="o", label="true")
    axes.plot(layers, mean, marker="s", label="posterior mean")
    axes.fill_between(layers, mean - std, mean + std, alpha=0.25, label="+/- 1 std")
    axes.set_xlabel("Layer index")
    axes.set_ylabel("Vs")
    axes.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with np.load(ASSETS / "held_out_case.npz", allow_pickle=False) as data:
        observed = data["phase"].astype(np.float32)
        case_model = data["model"].astype(np.float32)
        if data["source_row"].item() != SOURCE_ROW:
            raise ValueError("Unexpected held-out source row in the bundled fixture.")
    normalized_truth = 4.0 * (case_model - (UPPER + LOWER) / 2.0) / (UPPER - LOWER)
    true_model = physical_velocities(normalized_truth)

    # One CPU thread keeps matrix accumulation stable for the reference check.
    torch.set_num_threads(1)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    samples = draw_posterior(build_model(), observed)
    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    mse = float(np.mean((mean - true_model) ** 2))

    reference = json.loads((ASSETS / "reference_metrics.json").read_text(encoding="utf-8"))
    reference_mean = np.asarray(reference["posterior_mean"], dtype=np.float32)
    reference_std = np.asarray(reference["posterior_std"], dtype=np.float32)
    differences = {
        "mse_abs_diff": abs(mse - reference["parameter_mse"]),
        "posterior_mean_max_abs_diff": float(np.max(np.abs(mean - reference_mean))),
        "posterior_std_max_abs_diff": float(np.max(np.abs(std - reference_std))),
    }
    passed = all(value <= TOLERANCE for value in differences.values())
    status = "PASS" if passed else "FAIL"

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "posterior_summary.npz", posterior_samples=samples, posterior_mean=mean,
        posterior_std=std, true_model=true_model, selected_global_index=SOURCE_ROW,
        selected_test_index=0, random_seed=SEED, posterior_sample_count=SAMPLE_COUNT,
    )
    metrics = {
        "verification_status": status, "selected_global_index": SOURCE_ROW,
        "selected_test_index": 0, "random_seed": SEED, "posterior_sample_count": SAMPLE_COUNT,
        "device": "cpu", "checkpoint_loaded": True, "parameter_mse": mse,
        "comparison_tolerance": TOLERANCE, "comparison_diffs": differences,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_figure(output / "result.png", true_model, mean, std)
    print(f"Verification: {status} | held-out row {SOURCE_ROW} | {SAMPLE_COUNT} draws | MSE {mse:.10g}")
    if not passed:
        print(f"Reference differences: {differences}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
