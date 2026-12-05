"""The Gaussian-process prior on the node amplitudes, marginalised over the correlation length.

    pbar(A) = int d ell_low p(ell_low) N[A; 0, K(ell_low)]

K is a squared-exponential (Gibbs) kernel in s = ln(1+z) whose correlation length tapers from ell_low below z_break to
ell_high above it, plus the covariance of a Legendre mean function with Gaussian coefficients. p(ell_low) is an
inverse-gamma distribution. The integral is done by Gauss-Legendre quadrature in ln ell_low.

With transform = T, the prior is that of x = T A, i.e. N[x; 0, T K T^T] (used for the growth nodes, whose constant
offset is removed because only the shape D(z)/D(0) enters the likelihood).
"""
import numpy as np
from numpy.polynomial import legendre
from scipy.special import logsumexp
from scipy.stats import invgamma


class GPPrior:
    def __init__(self, z_nodes, sigma, ell_high, mean_basis_n, mean_basis_sigma, ell_prior_alpha, ell_prior_rate,
                 z_min=0.01, z_break=2.5, taper_k=4.0, n_quad=20, jitter=1e-6, transform=None):
        s = np.log1p(np.asarray(z_nodes, float))
        s_lo, s_break = np.log1p(z_min), np.log1p(z_break)
        taper = 1.0 / (1.0 + np.exp(-taper_k * (s - s_break)))      # 0 below z_break, 1 above
        self.s, self.taper, self.sigma, self.ell_high, self.jitter = s, taper, sigma, ell_high, jitter
        T = np.eye(len(s)) if transform is None else np.asarray(transform, float)

        # covariance of the mean function: Legendre polynomials in s rescaled to [-1, 1] on [z_min, z_break]
        x = 2.0 * (s - s_lo) / (s_break - s_lo) - 1.0
        B = np.stack([legendre.Legendre.basis(k)(x) * (1.0 - taper) for k in range(mean_basis_n)], axis=1)
        self.K_mean = mean_basis_sigma ** 2 * B @ B.T

        # quadrature in ln ell_low with the inverse-gamma density
        p_ell = invgamma(ell_prior_alpha, scale=ell_prior_rate)
        a, b = np.log(p_ell.ppf(1e-5)), np.log(p_ell.isf(1e-5))
        x_gl, w_gl = legendre.leggauss(n_quad)
        log_ell = 0.5 * (a + b) + 0.5 * (b - a) * x_gl
        self.log_w = np.log(w_gl) + np.log(0.5 * (b - a)) + p_ell.logpdf(np.exp(log_ell)) + log_ell

        self.inv_chol, self.logdet = [], []
        for ell_low in np.exp(log_ell):
            L = np.linalg.cholesky(T @ self.covariance(ell_low) @ T.T)
            self.inv_chol.append(np.linalg.inv(L))
            self.logdet.append(2.0 * np.log(np.diag(L)).sum())
        self.inv_chol, self.logdet, self.n = np.array(self.inv_chol), np.array(self.logdet), T.shape[0]

    def covariance(self, ell_low):
        """Prior covariance of the node amplitudes at a given correlation length."""
        ell = ell_low * (1.0 - self.taper) + self.ell_high * self.taper
        ell2 = ell[:, None] ** 2 + ell[None, :] ** 2
        ds2 = (self.s[:, None] - self.s[None, :]) ** 2
        K = self.sigma ** 2 * np.sqrt(2.0 * ell[:, None] * ell[None, :] / ell2) * np.exp(-ds2 / ell2)
        return K + self.K_mean + self.jitter * np.eye(len(self.s))

    def log_prob(self, A):
        """ln pbar(A) for A of shape (..., n), n the number of nodes (or of rows of the transform)."""
        A = np.asarray(A, float)
        r = np.einsum("kij,nj->kni", self.inv_chol, A.reshape(-1, self.n))      # L^-1 A for every quadrature node
        terms = (self.log_w - 0.5 * self.logdet - 0.5 * self.n * np.log(2 * np.pi))[:, None] - 0.5 * (r ** 2).sum(-1)
        return logsumexp(terms, axis=0).reshape(A.shape[:-1])
