"""Expansion rate of a flat universe with the neutrino content of the analysis.

The reconstruction assumes one massive neutrino of 0.06 eV and N_eff = 3.044. Below z ~ 30 the expansion rate is

    H(z)^2 = (100 km/s/Mpc)^2 [ omega_cb (1+z)^3 + omega_nu (1+z)^3 F_nu(z) + omega_r (1+z)^4 + omega_de rho_de(z)/rho_de(0) ],

where omega_r counts photons and the massless species, F_nu(z) -> 1 once the massive neutrino is non-relativistic, and
flatness fixes omega_de = h^2 - omega_cb - omega_nu - omega_r. F_nu, omega_nu and omega_r were tabulated with CLASS.
"""
import os

import numpy as np

C_KMS = 299792.458
_TABLE = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "neutrino_model_mnu006.npz"))
OMEGA_NU = float(_TABLE["omega_nu"])
OMEGA_R = float(_TABLE["omega_gamma"] + _TABLE["omega_ur"])


def F_nu(z):
    """rho_nu(z) / [rho_nu(0) (1+z)^3] for the 0.06 eV neutrino."""
    return np.interp(np.log1p(z), np.log1p(_TABLE["z"]), _TABLE["F_nu"])


def hubble(z, h, omega_cdm, omega_b, de_density=1.0):
    """H(z) in km/s/Mpc for a flat universe.

    de_density is rho_DE(z) / rho_DE(0), broadcastable against z; 1 gives a cosmological constant.
    """
    opz = 1.0 + z
    omega_cb = omega_cdm + omega_b
    omega_de = h ** 2 - omega_cb - OMEGA_NU - OMEGA_R
    E2 = omega_cb * opz ** 3 + OMEGA_NU * opz ** 3 * F_nu(z) + OMEGA_R * opz ** 4 + omega_de * de_density
    return 100.0 * np.sqrt(E2)


def cpl_density(z, w0, wa):
    """rho_DE(z) / rho_DE(0) for w(a) = w0 + wa (1 - a)."""
    return (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z))


def growth(z, hubble_of_z, omega_cdm, omega_b, z_start=300.0, n_steps=300):
    """Linear growth factor D(z) / D(0) in general relativity for any expansion history.

    Solves D'' + (2 + dln H/dln a) D' = 1.5 Omega_cb(a) D in ln a (' = d/dln a) from D = a at z_start to z = 0 with
    fourth-order Runge-Kutta; for the fiducial LCDM model this reproduces the CLASS growth of the analysis to 3e-5. hubble_of_z(z) returns H in km/s/Mpc and must
    accept an array of redshifts of shape (1, n) and return shape (batch, n); omega_cdm and omega_b have shape (batch, 1).
    As in the analysis, cold dark matter and baryons source the growth and neutrinos enter only through H.
    """
    x = np.linspace(-np.log1p(z_start), 0.0, 2 * n_steps + 1)              # ln a at the steps and half steps
    zz = np.expm1(-x)[None, :]
    H = np.asarray(hubble_of_z(zz), float)
    omega_cb = (np.asarray(omega_cdm, float) + np.asarray(omega_b, float)).reshape(-1, 1)
    om = omega_cb * (1.0 + zz) ** 3 / (H / 100.0) ** 2                       # Omega_cb(a)
    dlnH = np.gradient(np.log(H), x, axis=1)
    h = x[2] - x[0]

    def rhs(i, D, dD):
        return dD, -(2.0 + dlnH[:, i]) * dD + 1.5 * om[:, i] * D

    D = np.full(H.shape[0], np.exp(x[0]))
    dD = D.copy()
    Ds = [D]
    for i in range(0, 2 * n_steps, 2):                                      # one RK4 step from x[i] to x[i + 2]
        k1 = rhs(i, D, dD)
        k2 = rhs(i + 1, D + 0.5 * h * k1[0], dD + 0.5 * h * k1[1])
        k3 = rhs(i + 1, D + 0.5 * h * k2[0], dD + 0.5 * h * k2[1])
        k4 = rhs(i + 2, D + h * k3[0], dD + h * k3[1])
        D = D + h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        dD = dD + h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        Ds.append(D)
    Ds = np.array(Ds).T / D[:, None]                                        # D(a) / D(a = 1) at x[::2]
    lna = -np.log1p(np.asarray(z, float))
    return np.array([np.interp(lna, x[::2], d) for d in Ds])
