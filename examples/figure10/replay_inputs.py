"""Read and validate the frozen inputs for the single Figure 10 example."""

import numpy as np


SEEDS = (71311, 71312)
POSTERIOR_DRAWS = 16384


def load_arrays(path, shapes):
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in shapes}
    for key, shape in shapes.items():
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"{path}: invalid or nonfinite {key}, expected {shape}")
    return arrays


def read_observation(data):
    return load_arrays(data / "observation.npz", {
        "truth": (3,), "observed": (32,), "clean": (32,),
    })


def read_reference(data):
    reference = load_arrays(data / "quadrature_marginals.npz", {
        "axes": (3, 72), "marginal": (3, 72), "mean": (3,), "sd": (3,),
    })
    if (np.any(np.diff(reference["axes"], axis=1) <= 0) or np.any(reference["marginal"] < 0)
            or np.any(reference["sd"] <= 0)):
        raise ValueError("Invalid quadrature reference distribution")
    np.testing.assert_allclose(reference["marginal"].sum(axis=1), 1, rtol=0, atol=5e-12)
    return reference


def read_forecast(path, observation):
    draws = load_arrays(path, {
        "x": (POSTERIOR_DRAWS, 3), "logrho": (POSTERIOR_DRAWS, 3), "observed": (32,),
    })
    np.testing.assert_array_equal(draws["observed"], observation["observed"], err_msg=str(path))
    with np.load(path, allow_pickle=False) as source:
        if "truth" in source:
            np.testing.assert_array_equal(source["truth"], observation["truth"], err_msg=str(path))
    expected_logrho = np.array([2., 1., 2.5]) + np.array([.30, .35, .30]) * draws["x"]
    np.testing.assert_allclose(draws["logrho"], expected_logrho, rtol=1e-7, atol=1e-7, err_msg=str(path))
    return draws["logrho"].astype(np.float64)


class Marginal:
    """Continuous density recovered from the archived trapezoid masses."""

    def __init__(self, axis, mass):
        self.axis = axis
        dx = np.diff(axis)
        np.testing.assert_allclose(dx, dx[0], rtol=1e-11, atol=0)
        self.density = mass / dx[0]
        self.density[[0, -1]] *= 2
        areas = 0.5 * (self.density[:-1] + self.density[1:]) * dx
        total = areas.sum()
        self.density /= total
        self.cdf = np.r_[0., np.cumsum(areas) / total]

    def quantiles(self, prob):
        return np.interp(prob, self.cdf, self.axis)
