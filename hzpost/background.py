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
