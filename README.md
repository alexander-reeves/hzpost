# hzpost

A reusable posterior of the expansion history reconstructed in
*Localising the DESI dark-energy preference: joint reconstruction of cosmic expansion and growth*
(Reeves, [arXiv:TODO]). With it, any cosmological model that predicts $H(z)$ can be confronted with the combination of
CMB, DESI DR2 BAO, galaxy clustering, CMB lensing, redshift-space distortions and supernovae used in the paper, without
implementing any of these likelihoods.

## What is released

The paper reconstructs $H(z)$ with a Gaussian process (GP) on 34 nodes between $z = 0.01$ and $z = 20$, where it joins
$\Lambda$CDM: 30 nodes below $z = 2.5$, where the BAO and supernova data constrain $H(z)$, and 4 above. The
reconstruction is fitted jointly with the early-Universe parameters $\theta = (\omega_{\rm cdm}, \omega_b, \ln 10^{10}A_s, n_s, \tau)$. For each data
combination we release the posterior samples of the node amplitudes $A_i = \ln[H(z_i)/H_{\rm fid}(z_i)]$ and of
$\theta$, a normalising-flow estimate of their density, and the GP prior.

In all but one posterior the growth of structure follows from $H(z)$ through general relativity. In
`baseline_free_growth` the growth factor $D(z)$ is reconstructed with a second GP, on 34 nodes up to $z = 20$, and a
model predicts $D(z)$ as well as $H(z)$.

| name | data |
|---|---|
| `mock_cpl` | noiseless CPL mock ($w_0 = -0.4$, $w_a = -1.6$) of baseline + Pantheon+ |
| `baseline` | CMB + DESI DR2 BAO + 3x2pt + RSD |
| `baseline_pantheonplus` | baseline + Pantheon+ |
| `baseline_free_growth` | as `baseline`, with the growth history free |

CMB is the late-time-marginalised *Planck* PR4 posterior; 3x2pt is DESI Legacy Survey galaxy clustering, its
cross-correlation with ACT DR6 CMB lensing and the ACT DR6 lensing auto-spectrum; RSD is the BOSS/eBOSS $f\sigma_8$
measurements. See the paper for details.

## Installation

```bash
git clone https://github.com/alexander-reeves/hzpost
cd hzpost
pip install -e .
```

## Usage

The likelihood of a model with parameters $\phi$ is the posterior of the reconstruction divided by its priors,

$$\ln\mathcal{L}(\phi) = \ln q(A_M, \theta_M) - \ln \bar p_{\rm GP}(A_M) + {\rm const},$$

where $A_M$ are the node amplitudes predicted by the model, $q$ is the density estimate and $\bar p_{\rm GP}$ is the
GP prior. The only thing you provide is $H(z)$ at the 34 node redshifts, up to $z = 20$, and the early-Universe
parameters:

```python
import numpy as np
from hzpost import Posterior, background

post = Posterior("baseline")

def my_model(w0, wa, h, omega_cdm, omega_b, ln10As, n_s, tau):
    z = post.z_nodes
    # ---- insert the prediction of your model here: H(z) in km/s/Mpc ----
    rho_de = (1 + z) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))
    H = background.hubble(z, h, omega_cdm, omega_b, de_density=rho_de)
    # ----------------------------------------------------------------------
    return H, np.array([omega_cdm, omega_b, ln10As, n_s, tau])

H, theta = my_model(-0.8, -0.6, 0.67, 0.12, 0.0224, 3.04, 0.965, 0.055)
print(post.log_likelihood(H[None], theta[None]))
```

`background.hubble` adds matter, radiation and the neutrino of the analysis (one massive state of 0.06 eV,
$N_{\rm eff} = 3.044$) to a dark-energy density in a flat universe. A model that changes the expansion rate in another
way can compute `H` directly. Sample `log_likelihood` plus your prior with any sampler.

For `baseline_free_growth`, also pass the growth factor at `post.z_nodes_D`, in any normalisation (only the shape of
$D(z)$ enters). `background.growth` gives it in general relativity for any expansion history:

```python
post = Posterior("baseline_free_growth")
hubble = lambda z: background.hubble(z, 0.67, 0.12, 0.0224)              # your H(z); here LCDM
D = background.growth(post.z_nodes_D, hubble, np.array([[0.12]]), np.array([[0.0224]]))
theta = np.array([[0.12, 0.0224, 3.04, 0.965, 0.055]])
print(post.log_likelihood(hubble(post.z_nodes)[None], theta, D))
```

Four notebooks show the complete procedure:

- [`notebooks/01_mock_cpl_recovery.ipynb`](notebooks/01_mock_cpl_recovery.ipynb) constrains CPL with the CPL mock and
  recovers the injected cosmology. Start here.
- [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) does the same with the baseline data and compares with a
  direct CPL fit.
- [`notebooks/03_baseline_pantheonplus.ipynb`](notebooks/03_baseline_pantheonplus.ipynb) adds the Pantheon+ supernovae.
- [`notebooks/04_free_growth.ipynb`](notebooks/04_free_growth.ipynb) uses the free-growth posterior: CPL with the growth
  of general relativity, and the growth index $\gamma$ of $f = \Omega_m(a)^\gamma$ for a $\Lambda$CDM expansion history.

## Assumptions

The posterior can be reused for a model that

- shares the early-Universe physics of the analysis: $\Lambda$CDM before $z = 20$ with one massive neutrino of 0.06 eV
  and $N_{\rm eff} = 3.044$, and the early-Universe parameters within the uniform priors of the paper
  ($0.10 < \omega_{\rm cdm} < 0.15$, $0.018 < \omega_b < 0.026$, $2 < \ln 10^{10}A_s < 4$, $0.8 < n_s < 1.2$,
  $0.02 < \tau < 0.08$);
- is spatially flat;
- predicts the growth of structure and CMB lensing from $H(z)$ through general relativity, because the 3x2pt and RSD
  data constrain the expansion history partly through growth. `baseline_free_growth` takes the growth history from the
  model instead. In all posteriors the 3x2pt and RSD predictions use the linear matter power spectrum and the lensing
  kernels of general relativity.

The model sets $H(z)$ at all nodes up to $z = 20$ (with free growth, also $D(z)$). Above the highest BAO redshift,
$z = 2.33$, the data constrain the expansion history mainly through the distance to last scattering, i.e. through the
integral of $1/H$ rather than its redshift dependence, so a model is constrained there by how much its distance between
$z = 2.33$ and recombination differs from that of $\Lambda$CDM.

## Validation

`scripts/validate_cpl.py` projects every posterior onto CPL and compares with a direct CPL fit, i.e. CPL sampled in the
full likelihood of the same data (medians and 68% intervals):

| posterior | | projection | direct CPL fit | injected |
|---|---|---|---|---|
| `mock_cpl` | $w_0$ | $-0.400^{+0.052}_{-0.050}$ | $-0.396^{+0.055}_{-0.053}$ | -0.40 |
|  | $w_a$ | $-1.608^{+0.190}_{-0.197}$ | $-1.621^{+0.197}_{-0.205}$ | -1.60 |
| `baseline` | $w_0$ | $-0.495^{+0.216}_{-0.158}$ | $-0.468^{+0.222}_{-0.204}$ |  |
|  | $w_a$ | $-1.565^{+0.435}_{-0.659}$ | $-1.657^{+0.585}_{-0.662}$ |  |
| `baseline_pantheonplus` | $w_0$ | $-0.825^{+0.063}_{-0.062}$ | $-0.833^{+0.057}_{-0.055}$ |  |
|  | $w_a$ | $-0.673^{+0.243}_{-0.247}$ | $-0.650^{+0.207}_{-0.220}$ |  |
| `baseline_free_growth` | $w_0$ | $-0.436^{+0.223}_{-0.177}$ | $-0.468^{+0.222}_{-0.204}$ |  |
|  | $w_a$ | $-1.743^{+0.497}_{-0.684}$ | $-1.657^{+0.585}_{-0.662}$ |  |

For the mock, the projection recovers the injected cosmology and agrees with the direct fit. For the data, the
posterior means of the projection differ from those of the direct fit by at most 0.22 standard deviations (of the
direct fit) in $w_0$ and $w_a$, and the 68% intervals agree in width to within 15%.

## Files

- `data/posteriors/<name>.npz`: samples `A` (n x 34) and `theta` (n x 5), `weights`, `z_nodes`, `H_fid` (km/s/Mpc),
  the priors on `theta` and the GP prior settings. The chains with 3x2pt were sampled with ACT lensing bandpowers
  $8 \leq L \leq 339$; their `weights` apply the $L \geq 40$ cut of the paper by importance sampling (effective sample
  fraction 0.97). Elsewhere the weights are 1. `baseline_free_growth` also has `A_D` (n x 34),
  $\ln[D(z_i)/D_{\rm fid}(z_i)]$ at `z_nodes_D`, and `D_fid`.
- `data/flows/<name>.*`: the density estimate (whitening and five flows, `flowjax` 19.1.0). Refit with
  `python scripts/train_flows.py <name>`.
- `data/direct_cpl/<name>.npz`: direct CPL fits to the same data, for comparison.
- `scripts/make_release_data.py`: how the files were made from the chains of the paper (runs only where the chains are).

## Citation

```bibtex
TODO
```
