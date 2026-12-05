"""The Gaussian-process prior on the node amplitudes, marginalised over the correlation length.

    pbar(A) = int d ell_low p(ell_low) N[A; 0, K(ell_low)]

K is a squared-exponential (Gibbs) kernel in s = ln(1+z) whose correlation length tapers from ell_low below z_break to
ell_high above it, plus the covariance of a Legendre mean function with Gaussian coefficients. p(ell_low) is an
inverse-gamma distribution. The integral is done by Gauss-Legendre quadrature in ln ell_low.
"""
import numpy as np
from numpy.polynomial import legendre
from scipy.special import logsumexp
from scipy.stats import invgamma


class GPPrior:
    def __init__(self, z_nodes, sigma, ell_high, mean_basis_n, mean_basis_sigma, ell_prior_alpha, ell_prior_rate,
                 z_min=0.01, z_break=2.5, taper_k=4.0, n_quad=20, jitter=1e-6):
        s = np.log1p(np.asarray(z_nodes, float))
        s_lo, s_break = np.log1p(z_min), np.log1p(z_break)
        taper = 1.0 / (1.0 + np.exp(-taper_k * (s - s_break)))      # 0 below z_break, 1 above

        # covariance of the mean function: Legendre polynomials in s rescaled to [-1, 1] on [z_min, z_break]
        x = 2.0 * (s - s_lo) / (s_break - s_lo) - 1.0
        B = np.stack([legendre.Legendre.basis(k)(x) * (1.0 - taper) for k in range(mean_basis_n)], axis=1)
        K_mean = mean_basis_sigma ** 2 * B @ B.T

        # quadrature in ln ell_low with the inverse-gamma density
        p_ell = invgamma(ell_prior_alpha, scale=ell_prior_rate)
        a, b = np.log(p_ell.ppf(1e-5)), np.log(p_ell.isf(1e-5))
        x_gl, w_gl = legendre.leggauss(n_quad)
        log_ell = 0.5 * (a + b) + 0.5 * (b - a) * x_gl
        self.log_w = np.log(w_gl) + np.log(0.5 * (b - a)) + p_ell.logpdf(np.exp(log_ell)) + log_ell

        self.inv_chol, self.logdet = [], []
        for ell_low in np.exp(log_ell):
            ell = ell_low * (1.0 - taper) + ell_high * taper
            ell2 = ell[:, None] ** 2 + ell[None, :] ** 2
            K = sigma ** 2 * np.sqrt(2.0 * ell[:, None] * ell[None, :] / ell2) * np.exp(-(s[:, None] - s[None, :]) ** 2 / ell2)
            L = np.linalg.cholesky(K + K_mean + jitter * np.eye(len(s)))
            self.inv_chol.append(np.linalg.inv(L))
            self.logdet.append(2.0 * np.log(np.diag(L)).sum())
        self.inv_chol, self.logdet, self.n = np.array(self.inv_chol), np.array(self.logdet), len(s)

    def log_prob(self, A):
        """ln pbar(A) for A of shape (..., n_nodes)."""
        A = np.asarray(A, float)
        r = np.einsum("kij,nj->kni", self.inv_chol, A.reshape(-1, self.n))      # L^-1 A for every quadrature node
        terms = (self.log_w - 0.5 * self.logdet - 0.5 * self.n * np.log(2 * np.pi))[:, None] - 0.5 * (r ** 2).sum(-1)
        return logsumexp(terms, axis=0).reshape(A.shape[:-1])
