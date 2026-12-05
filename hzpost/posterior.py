"""Load a released posterior and evaluate the likelihood of a model that predicts H(z).

The reconstruction samples the node amplitudes A_i = ln[H(z_i) / H_fid(z_i)] at 30 redshifts below z = 2.5 and the
early-Universe parameters theta = (omega_cdm, omega_b, ln10^{10}A_s, n_s, tau). Its posterior is

    p(A, theta | d)  propto  L(d | A, theta) pbar_GP(A) p(theta),

and p(theta) is uniform. The likelihood of any model that predicts A and theta is therefore

    ln L = ln q(A, theta) - ln pbar_GP(A) + const,

with q a density estimate of the posterior (density.py) and pbar_GP the GP prior (gp_prior.py).
"""
import os

import numpy as np

from .density import Density
from .gp_prior import GPPrior

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def available():
    return sorted(f[:-4] for f in os.listdir(f"{DATA}/posteriors") if f.endswith(".npz"))


class Posterior:
    def __init__(self, name, load_density=True):
        d = np.load(f"{DATA}/posteriors/{name}.npz")
        self.name, self.label = name, str(d["label"])
        self.z_nodes, self.H_fid = d["z_nodes"], d["H_fid"]
        self.theta_names = [str(t) for t in d["theta_names"]]
        self.theta_lo, self.theta_hi = d["theta_lo"], d["theta_hi"]
        self.A, self.theta, self.weights = d["A"].astype(float), d["theta"].astype(float), d["weights"].astype(float)
        self.truth = {k[6:]: float(d[k]) for k in d.files if k.startswith("truth_")}
        self.gp_prior = GPPrior(self.z_nodes, d["gp_sigma"], d["gp_ell_high"], int(d["gp_mean_basis_n"]),
                                d["gp_mean_basis_sigma"], d["gp_ell_prior_alpha"], d["gp_ell_prior_rate"],
                                z_min=d["gp_z_min"], z_break=d["gp_z_break"], taper_k=d["gp_taper_k"])
        self.density = Density.load(f"{DATA}/flows/{name}") if load_density else None

    @property
    def samples(self):
        """Posterior samples x = (A_1..A_30, theta), shape (n, 35)."""
        return np.hstack([self.A, self.theta])

    def log_likelihood(self, H_nodes, theta):
        """ln L of a model that predicts H (km/s/Mpc) at the node redshifts and the early-Universe parameters.

        H_nodes has shape (..., 30) and theta (..., 5), in the order of self.theta_names. Outside the priors of the
        reconstruction on theta the likelihood is zero.
        """
        A = np.log(np.asarray(H_nodes, float) / self.H_fid)
        theta = np.asarray(theta, float)
        lnL = self.density.log_prob(np.concatenate([A, theta], axis=-1).reshape(-1, A.shape[-1] + theta.shape[-1]))
        lnL = lnL.reshape(A.shape[:-1]) - self.gp_prior.log_prob(A)
        inside = np.all((theta >= self.theta_lo) & (theta <= self.theta_hi), axis=-1)
        return np.where(inside, lnL, -np.inf)
