"""A continuous estimate q(x) of the posterior density from its samples, x = (A, theta).

The samples are whitened (mean removed, rotated into the eigenbasis of their covariance, scaled to unit variance). The
leading components that carry 99% of the variance are modelled by an average of normalising flows (masked
autoregressive flows with rational-quadratic splines, flowjax), mixed with a standard normal of weight 5%; the
remaining components are modelled as independent standard normals.
"""
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import paramax
from flowjax.bijections import RationalQuadraticSpline
from flowjax.distributions import Normal
from flowjax.flows import masked_autoregressive_flow
from flowjax.train import fit_to_data

FLOW = dict(knots=8, flow_layers=5, nn_width=64, nn_depth=2)
FLOOR = 0.05


def _flow(k, clip, seed=0):
    return masked_autoregressive_flow(jax.random.key(seed), base_dist=Normal(jnp.zeros(k, dtype=jnp.float32)),
                                      transformer=RationalQuadraticSpline(knots=FLOW["knots"], interval=clip + 0.5),
                                      flow_layers=FLOW["flow_layers"], nn_width=FLOW["nn_width"], nn_depth=FLOW["nn_depth"])


class WeightedNLL:
    """Mean negative log density of weighted samples."""

    @eqx.filter_jit
    def __call__(self, params, static, x, w, key=None):
        dist = paramax.unwrap(eqx.combine(params, static))
        return -(w * dist.log_prob(x)).sum() / w.sum()


class Density:
    def __init__(self, mean, white, k, clip, flows):
        self.mean, self.white, self.k, self.clip, self.flows = mean, white, int(k), float(clip), flows
        self.log_det = float(np.linalg.slogdet(white)[1])           # ln|det| of the whitening Jacobian
        self._lq = jax.jit(lambda u: jax.scipy.special.logsumexp(jnp.stack([f.log_prob(u) for f in flows]), axis=0)
                           - jnp.log(len(flows)))

    @classmethod
    def fit(cls, x, weights, var_frac=0.99, seeds=(11, 23, 42, 7, 99), max_epochs=1500, verbose=True):
        x, w = np.asarray(x, float), np.asarray(weights, float)
        mean = np.average(x, axis=0, weights=w)
        lam, V = np.linalg.eigh(np.cov(x, rowvar=False, aweights=w))
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]
        white = (V / np.sqrt(lam)).T
        u = (x - mean) @ white.T
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), var_frac) + 1)
        clip = float(max(10.5, np.percentile(np.abs(u[:, :k]), 99.99) + 0.5))
        data = (jnp.asarray(np.clip(u[:, :k], -clip, clip), dtype=jnp.float32), jnp.asarray(w / w.mean(), dtype=jnp.float32))
        flows = []
        for seed in seeds:
            steps = max_epochs * max(1, int(0.9 * len(u)) // 512)
            opt = optax.chain(optax.clip_by_global_norm(1.0),
                              optax.adamw(optax.cosine_decay_schedule(3e-4, decay_steps=steps, alpha=0.03), weight_decay=1e-3))
            f, losses = fit_to_data(jax.random.key(seed), _flow(k, clip, seed), data, loss_fn=WeightedNLL(), optimizer=opt,
                                    max_epochs=max_epochs, batch_size=512, max_patience=150, show_progress=False)
            if verbose:
                print(f"  flow {seed}: {len(losses['train'])} epochs, validation loss {float(losses['val'][-1]):.3f}")
            flows.append(f)
        return cls(mean, white, k, clip, flows)

    def log_prob(self, x):
        u = (np.atleast_2d(x) - self.mean) @ self.white.T
        head, rest = u[:, :self.k], u[:, self.k:]
        gauss = lambda v: -0.5 * (v ** 2).sum(1) - 0.5 * v.shape[1] * np.log(2 * np.pi)
        lq = np.asarray(self._lq(jnp.asarray(head, dtype=jnp.float32)), dtype=float)
        return np.logaddexp(np.log(1 - FLOOR) + lq, np.log(FLOOR) + gauss(head)) + gauss(rest) + self.log_det

    def save(self, path):
        eqx.tree_serialise_leaves(f"{path}.eqx", self.flows)
        np.savez(f"{path}.npz", mean=self.mean, white=self.white)
        json.dump(dict(k=self.k, clip=self.clip, n_flows=len(self.flows), **FLOW), open(f"{path}.json", "w"), indent=1)

    @classmethod
    def load(cls, path):
        meta = json.load(open(f"{path}.json"))
        w = np.load(f"{path}.npz")
        like = [_flow(meta["k"], meta["clip"]) for _ in range(meta["n_flows"])]
        return cls(w["mean"], w["white"], meta["k"], meta["clip"], eqx.tree_deserialise_leaves(f"{path}.eqx", like))
