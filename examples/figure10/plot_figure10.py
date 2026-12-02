"""Regenerate Figure 10 from the frozen magnetotelluric example."""

import argparse
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy.stats import gaussian_kde

import physics
from replay_inputs import Marginal, SEEDS, load_arrays, read_forecast, read_observation, read_reference


EXAMPLE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = EXAMPLE_ROOT.parents[1] / "outputs" / "figure10"


STYLES = {
    "exact": ("Exact Bayesian reference", "#242424", "-"),
    "giion_raw": ("GI-ION", "#2461A5", "-"),
    "inn_direct32": ("Standard INN (Direct 32D)", "#198660", "--"),
    "inn_spectral8": ("Standard INN (Spectral 8D)", "#AE681A", (0, (4, 2, 1, 2))),
    "mcmc": ("Four-chain MCMC", "#862FA5", (0, (1.8, 1.3))),
}
TRUE = "#BD3436"
PALE_BLUE = "#B9D3E9"


def mcmc_ensemble(data, obs):
    path = data / "mcmc_chains.npz"
    archived = load_arrays(path, {
        "x": (4, 24000, 3), "score_positions": (4096,), "truth": (3,),
        "observed": (32,), "clean": (32,),
    })
    for name in ("truth", "observed", "clean"):
        np.testing.assert_array_equal(archived[name], obs[name], err_msg=f"{path}: {name}")

    scored_path = data / "mcmc_scored_subset.npz"
    scored = read_forecast(scored_path, obs)
    selected = archived["x"][:, archived["score_positions"]].reshape(-1, 3)
    with np.load(scored_path, allow_pickle=False) as score_archive:
        np.testing.assert_array_equal(selected, score_archive["x"])
    np.testing.assert_allclose(physics.standard_model(selected), scored, rtol=1e-7, atol=1e-7)

    diagnostic_path = data / "mcmc_diagnostics.json"
    diagnostics = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    result = next(item for item in diagnostics["cases"] if item["model"] == 1)
    quantities = result["quantities"].values()
    gate = {"max_rhat": max(item["rhat"] for item in quantities),
            "min_bulk_ess": min(item["bulk_ess"] for item in quantities),
            "min_tail_ess": min(item["tail_ess"] for item in quantities),
            "max_mcse_over_sd": max(item["mcse_mean_over_sd"] for item in quantities)}
    if (not result["passed"] or gate["max_rhat"] > 1.01 or gate["min_bulk_ess"] < 400
            or gate["min_tail_ess"] < 400 or gate["max_mcse_over_sd"] > .05):
        raise ValueError("The displayed MCMC case must pass every convergence check")
    draws = physics.standard_model(archived["x"].reshape(-1, 3))
    receipt = {"case_index": 0, "model": result["model"], "chain_shape": list(archived["x"].shape),
               "draws_retained_unthinned": len(draws), "frozen_observations_match": True,
               "scored_subensemble_matches_full_chains": True, "diagnostics": gate,
               "chains": path.relative_to(EXAMPLE_ROOT).as_posix(),
               "diagnostic_source": diagnostic_path.relative_to(EXAMPLE_ROOT).as_posix(),
               "neural_training_seeds": list(SEEDS), "giion_branch": "direct with Maxwell physics"}
    return draws, receipt


def figures(output):
    data = EXAMPLE_ROOT / "data"
    obs, ref = read_observation(data), read_reference(data)
    truth = physics.standard_model(obs["truth"])
    draws = {"exact": physics.standard_model(load_arrays(
        data / "quadrature_draws.npz", {"x": (4096, 3)})["x"])}
    neural_methods = ("giion_raw", "inn_direct32", "inn_spectral8")
    data_prefixes = ("giion", "inn_direct32", "inn_spectral8")
    for key, prefix in zip(neural_methods, data_prefixes, strict=True):
        draws[key] = np.concatenate([read_forecast(data / f"{prefix}_{seed}.npz", obs)
                                     for seed in SEEDS])
    draws["mcmc"], receipt = mcmc_ensemble(data, obs)
    marginal = [Marginal(physics.PRIOR_MEAN[i] + physics.PRIOR_SD[i] * ref["axes"][i], ref["marginal"][i])
                for i in range(3)]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 9,
                         "axes.titlesize": 9.5, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9AA4AD", "lines.linewidth": 1.35})
    fig, axs = plt.subplots(2, 3, figsize=(10.35, 6.25))
    fig.subplots_adjust(left=.077, right=.984, top=.938, bottom=.215, wspace=.33, hspace=.50)
    profile = axs[0, 0]
    depth = np.array([0., 300., 300., 1000., 1000., 1450.])
    profile.plot(10**np.repeat(truth, 2), depth, color=TRUE, linestyle="--", lw=1.35, zorder=8)
    for key, (_, color, line) in STYLES.items():
        if key == "exact":
            bands = np.stack([item.quantiles([.05, .5, .95]) for item in marginal], axis=1)
        else:
            bands = np.quantile(draws[key], [.05, .5, .95], axis=0)
        low, median, high = 10**np.repeat(bands, 2, axis=1)
        profile.fill_betweenx(depth, low, high, color=color, alpha=.06 if key == "mcmc" else .11, lw=0)
        profile.plot(median, depth, color=color, linestyle=line, zorder=6 if key == "mcmc" else 5)
    profile.set_xscale("log")
    profile.set_ylim(depth[-1], depth[0])
    profile.set_xlabel(r"Resistivity $\rho$ ($\Omega\,\mathrm{m}$)")
    profile.set_ylabel("Depth (m)")

    def physical_response(logrho):
        values = physics.surface(logrho).reshape(-1, len(physics.FREQUENCIES), 2)
        values[..., 0] = physics.RHO_REF * np.exp(2 * values[..., 0])
        values[..., 1] = np.rad2deg(values[..., 1])
        return values

    response = {key: np.quantile(physical_response(x), [.05, .5, .95], axis=0) for key, x in draws.items()}
    true_response = physical_response(truth)[0]
    data = obs["observed"].reshape(-1, 2).copy()
    data[:, 0] = physics.RHO_REF * np.exp(2 * data[:, 0])
    data[:, 1] = np.rad2deg(data[:, 1])
    for j, ax in enumerate(axs[0, 1:]):
        ax.plot(physics.FREQUENCIES, true_response[:, j], color=TRUE, linestyle="--", lw=1.2, zorder=5)
        for key, (_, color, line) in STYLES.items():
            low, median, high = response[key][:, :, j]
            ax.fill_between(physics.FREQUENCIES, low, high, color=color, alpha=.06 if key == "mcmc" else .10, lw=0)
            ax.plot(physics.FREQUENCIES, median, color=color, linestyle=line, zorder=4 if key == "mcmc" else 2)
        ax.scatter(physics.FREQUENCIES, data[:, j], s=15, marker="o", facecolors="white",
                   edgecolors="#343D45", linewidth=.75, zorder=10)
        ax.set_xscale("log")
        ax.set_xlabel("Frequency (Hz)")
    axs[0, 1].set_yscale("log")
    axs[0, 1].set_yticks([10, 20, 40, 80], labels=["10", "20", "40", "80"])
    axs[0, 1].yaxis.set_minor_formatter(NullFormatter())
    axs[0, 1].set_ylabel(r"Apparent resistivity $\rho_a$ ($\Omega\,\mathrm{m}$)")
    axs[0, 2].set_ylabel(r"Impedance phase $\phi$ (degrees)")

    for i, ax in enumerate(axs[1]):
        means = [physics.standard_model(ref["mean"])[i]] + [draws[key][:, i].mean() for key in neural_methods]
        spreads = [physics.PRIOR_SD[i]*ref["sd"][i]] + [draws[key][:, i].std() for key in neural_methods]
        low = min(truth[i], *(mu - 4.5*sd for mu, sd in zip(means, spreads)))
        high = max(truth[i], *(mu + 4.5*sd for mu, sd in zip(means, spreads)))
        grid = np.linspace(low, high, 420)
        exact = np.interp(grid, marginal[i].axis, marginal[i].density, left=0, right=0)
        ax.plot(grid, exact, color=STYLES["exact"][1], lw=1.5, zorder=8)
        for key, (_, color, line) in list(STYLES.items())[1:]:
            density = gaussian_kde(draws[key][:, i])(grid)
            if key == "giion_raw":
                ax.fill_between(grid, 0., density, color=PALE_BLUE, alpha=.63, lw=0)
            ax.plot(grid, density, color=color, linestyle=line, zorder=8.5 if key == "mcmc" else 6)
        ax.axvline(truth[i], color=TRUE, linestyle="--", lw=1.35, zorder=9)
        ax.set_xlim(low, high)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$\log_{10}[\rho/(\Omega\,\mathrm{m})]$")
    axs[1, 0].set_ylabel("Posterior density")

    titles = ("Resistivity profile", "Apparent resistivity", "Impedance phase",
              "Layer 1 · 0–300 m", "Layer 2 · 300–1,000 m", "Layer 3 · below 1,000 m")
    for k, (ax, title) in enumerate(zip(axs.flat, titles, strict=True)):
        ax.set_title(f"({chr(97 + k)})  {title}", loc="left", fontweight="semibold", pad=7)
        ax.grid(True, color="#E3E8EE", linewidth=.65, zorder=-2)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], color=TRUE, linestyle="--", label="True model"),
               Line2D([], [], color="#343D45", marker="o", linestyle="None", markerfacecolor="white",
                      markersize=4, label="Observed data")]
    legend_styles = [STYLES[key] for key in ("exact", "mcmc", *neural_methods)]
    handles.extend(Line2D([], [], color=color, linestyle=linestyle, label=label)
                   for label, color, linestyle in legend_styles)
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .055), ncol=4,
                        frameon=False, columnspacing=1.3, handlelength=2.1, fontsize=8.6)
    fig.text(.5, .026, "Lines show posterior medians in (a)–(c). Shading marks central 90% intervals. Bands in (b)–(c) use noiseless forward responses.",
             ha="center", va="center", color="#4B545D", fontsize=8.1)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bounds = legend.get_window_extent(renderer)
    if any(legend_bounds.overlaps(ax.xaxis.label.get_window_extent(renderer)) for ax in axs.flat):
        raise ValueError("The revised legend overlaps axis labels")
    output.mkdir(parents=True, exist_ok=False)
    for format in ("pdf", "png"):
        with (output / f"mt1d_fig10_comparison_mcmc.{format}").open("xb") as file:
            fig.savefig(file, format=format, dpi=360, facecolor="white")
    with (output / "figure10_mcmc_receipt.json").open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2, allow_nan=False)
        file.write("\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="New output directory (default: outputs/figure10)")
    args = parser.parse_args()
    figures(args.output)
