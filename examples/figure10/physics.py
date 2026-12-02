"""Three-layer isotropic MT: z down, exp(+i omega t), Z=Ex/Hy.

All logs in the PDE are natural; inversion parameters are log10 rho (ohm m).
No original experiment code or data is imported or modified.
"""
import numpy as np

MU0 = 4e-7 * np.pi
THICKNESS = np.array([300.0, 700.0])
FREQUENCIES = np.geomspace(0.1, 100.0, 16)
PRIOR_MEAN = np.array([2.0, 1.0, 2.5])
PRIOR_SD = np.array([0.30, 0.35, 0.30])
RHO_REF = 100.0


def transfer(load, rho, distance, frequency):
    omega = 2 * np.pi * np.asarray(frequency)
    k = np.sqrt(1j * omega * MU0 / rho)
    intrinsic = np.sqrt(1j * omega * MU0 * rho)
    t = np.tanh(k * distance)
    return intrinsic * (load + intrinsic * t) / (intrinsic + load * t)


def impedance(logrho, frequency=FREQUENCIES, depth=0.0):
    m = np.asarray(logrho, dtype=np.float64)
    if m.shape[-1] != 3:
        raise ValueError('Expected three log10 resistivities')
    rho = 10.0 ** m
    f = np.atleast_1d(frequency)
    omega = 2 * np.pi * f
    z = np.sqrt(1j * omega * MU0 * rho[..., 2, None])
    if depth < 1000.0:
        z = transfer(z, rho[..., 1, None], 1000.0 - max(depth, 300.0), f)
    if depth < 300.0:
        z = transfer(z, rho[..., 0, None], 300.0 - depth, f)
    return z


def field(logrho, depths, frequency=FREQUENCIES):
    ref = np.sqrt(MU0 * (2 * np.pi * np.asarray(frequency)) * RHO_REF)
    return np.stack([np.log(impedance(logrho, frequency, float(z)) / ref)
                     for z in depths], axis=-2)


def surface(logrho):
    w = field(logrho, [0.0])[..., 0, :]
    return np.stack([w.real, w.imag], axis=-1).reshape(*w.shape[:-1], -1)


def standard_model(x):
    return PRIOR_MEAN + PRIOR_SD * np.asarray(x)
