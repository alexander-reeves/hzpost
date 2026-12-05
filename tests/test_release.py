"""python -m pytest tests  (a few minutes)"""
import numpy as np
import pytest

from hzpost import Posterior, available, background


@pytest.mark.parametrize("name", available())
def test_posterior(name):
    post = Posterior(name)
    # H_fid is the LCDM reference of background.hubble
    assert np.allclose(background.hubble(post.z_nodes, 0.67, 0.12, 0.02), post.H_fid, rtol=1e-10)
    # the GP prior is a normalised mixture over the correlation length
    assert np.isclose(np.exp(post.gp_prior.log_w).sum(), 1.0, atol=1e-3)
    # the likelihood is finite at posterior samples and zero outside the priors on theta
    H = post.H_fid * np.exp(post.A[:20])
    assert np.all(np.isfinite(post.log_likelihood(H, post.theta[:20])))
    theta = post.theta[:1].copy()
    theta[0, -1] = 0.5                                       # tau outside [0.02, 0.08]
    assert post.log_likelihood(H[:1], theta)[0] == -np.inf


def test_density_follows_samples():
    """ln q is higher at the posterior samples than at points displaced by 3 sigma along each principal direction."""
    post = Posterior("baseline")
    x = post.samples[:200]
    shifted = x + 3.0 * np.linalg.inv(post.density.white)[:, 0]
    assert np.mean(post.density.log_prob(x)) > np.mean(post.density.log_prob(shifted)) + 3.0
