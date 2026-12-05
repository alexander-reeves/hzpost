"""Load a released posterior and evaluate the likelihood of a model that predicts H(z).

The reconstruction samples the node amplitudes A_i = ln[H(z_i) / H_fid(z_i)] at 34 redshifts up to z = 20 (30 below
z_break = 2.5, where the data constrain H(z), and 4 above, up to the matching to LCDM at z = 20) and the
early-Universe parameters theta = (omega_cdm, omega_b, ln10^{10}A_s, n_s, tau). Its posterior is

    p(A, theta | d)  propto  L(d | A, theta) pbar_GP(A) p(theta),

and p(theta) is uniform. The likelihood of any model that predicts A and theta is therefore

    ln L = ln q(A, theta) - ln pbar_GP(A) + const,

with q a density estimate of the posterior (density.py) and pbar_GP the GP prior (gp_prior.py).

In the free-growth posterior the growth history is a second GP, A_D,i = ln[D(z_i) / D_fid(z_i)] at 34 nodes up to
z = 20. Only the shape D(z)/D(0) enters the likelihood, so its constant offset is removed: the released growth
variables are x_D = T A_D with T = (I - 1 1^T / 34) without its last row, and the model needs D(z) only up to a
normalisation.

With low_z_only=True the likelihood uses only the 30 nodes below z_break: the expansion history above z = 2.5 is then
left to the GP prior of the reconstruction instead of being set by the model. Comparing the two shows how much of a
model's constraint comes from the expansion history above the highest BAO redshift.
"""
import os

import numpy as np

from .density import Density
from .gp_prior import GPPrior

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def available():
    return sorted(f[:-4] for f in os.listdir(f"{DATA}/posteriors") if f.endswith(".npz"))


class Posterior:
    def __init__(self, name, load_density=True, low_z_only=False):
        d = np.load(f"{DATA}/posteriors/{name}.npz")
        self.name, self.label, self.low_z_only = name, str(d["label"]), low_z_only
        keep = d["z_nodes"] < d["gp_z_break"] if low_z_only else np.ones(len(d["z_nodes"]), bool)
        self.z_nodes, self.H_fid = d["z_nodes"][keep], d["H_fid"][keep]
        self.theta_names = [str(t) for t in d["theta_names"]]
        self.theta_lo, self.theta_hi = d["theta_lo"], d["theta_hi"]
        self.A, self.theta, self.weights = d["A"][:, keep].astype(float), d["theta"].astype(float), d["weights"].astype(float)
        self.truth = {k[6:]: float(d[k]) for k in d.files if k.startswith("truth_")}
        self.gp_prior = GPPrior(self.z_nodes, d["gp_sigma"], d["gp_ell_high"], int(d["gp_mean_basis_n"]),
                                d["gp_mean_basis_sigma"], d["gp_ell_prior_alpha"], d["gp_ell_prior_rate"],
                                z_min=d["gp_z_min"], z_break=d["gp_z_break"], taper_k=d["gp_taper_k"])
        self.free_growth = "A_D" in d.files
        if self.free_growth:
            self.z_nodes_D, self.D_fid, self.A_D = d["z_nodes_D"], d["D_fid"], d["A_D"].astype(float)
            n = len(self.z_nodes_D)
            self.growth_transform = (np.eye(n) - 1.0 / n)[:-1]
            self.gp_prior_D = GPPrior(self.z_nodes_D, d["gp_sigma"], d["gp_ell_high"], int(d["gp_mean_basis_n"]),
                                      d["gp_mean_basis_sigma"], d["gp_ell_prior_alpha"], d["gp_ell_prior_rate"],
                                      z_min=d["gp_z_min"], z_break=d["gp_z_break"], taper_k=d["gp_taper_k"],
                                      transform=self.growth_transform)
        self.density = Density.load(f"{DATA}/{'flows_lowz' if low_z_only else 'flows'}/{name}") if load_density else None

    @property
    def samples(self):
        """Posterior samples x = (A, theta), or (A, x_D, theta) with free growth."""
        if self.free_growth:
            return np.hstack([self.A, self.A_D @ self.growth_transform.T, self.theta])
        return np.hstack([self.A, self.theta])

    def log_likelihood(self, H_nodes, theta, D_nodes=None):
        """ln L of a model that predicts H (km/s/Mpc) at the node redshifts and the early-Universe parameters.

        H_nodes has shape (..., len(self.z_nodes)), i.e. 34 nodes up to z = 20 (30 with low_z_only), and theta (..., 5), in the order of self.theta_names. For the free-growth posterior,
        D_nodes is the growth factor at the 34 redshifts self.z_nodes_D, in any normalisation. Outside the priors of the
        reconstruction on theta the likelihood is zero.
        """
        A = np.log(np.asarray(H_nodes, float) / self.H_fid)
        theta = np.asarray(theta, float)
        lnL = -self.gp_prior.log_prob(A)
        parts = [A]
        if self.free_growth:
            if D_nodes is None:
                raise ValueError(f"{self.name} is a free-growth posterior: pass D_nodes at self.z_nodes_D")
            x_D = np.log(np.asarray(D_nodes, float) / self.D_fid) @ self.growth_transform.T
            lnL = lnL - self.gp_prior_D.log_prob(x_D)
            parts.append(x_D)
        parts.append(theta)
        x = np.concatenate(parts, axis=-1)
        lnL = lnL + self.density.log_prob(x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1])
        inside = np.all((theta >= self.theta_lo) & (theta <= self.theta_hi), axis=-1)
        return np.where(inside, lnL, -np.inf)
