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
| `baseline` | CMB + DESI DR2 BAO + 3x2pt + RSD |
| `baseline_pantheonplus` | baseline + Pantheon+ |
| `baseline_desdovekie` | baseline + DES-Dovekie |
| `baseline_union31` | baseline + Union3.1 |
| `cmb_desi` | CMB + DESI DR2 BAO |
| `baseline_free_growth` | as `baseline`, with the growth history free |
| `mock_cpl` | noiseless CPL mock ($w_0 = -0.4$, $w_a = -1.6$) of baseline + Pantheon+ |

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

Three notebooks show the complete procedure:

- [`notebooks/01_cpl_from_the_posterior.ipynb`](notebooks/01_cpl_from_the_posterior.ipynb) constrains CPL with each
  released posterior and compares with direct CPL fits to the same data.
- [`notebooks/02_mock_cpl_recovery.ipynb`](notebooks/02_mock_cpl_recovery.ipynb) recovers the injected cosmology of the
  CPL mock.
- [`notebooks/03_free_growth.ipynb`](notebooks/03_free_growth.ipynb) uses the free-growth posterior: CPL with the growth
  of general relativity, and the growth index $\gamma$ of $f = \Omega_m(a)^\gamma$ for a $\Lambda$CDM expansion history.

The first takes about eight minutes on four CPU cores (five posteriors), the second about one minute and the third about
six minutes.

## Assumptions

The posterior can be reused for a model that

- shares the early-Universe physics of the analysis: $\Lambda$CDM before $z = 20$ with one massive neutrino of 0.06 eV
  and $N_{\rm eff} = 3.044$, and the early-Universe parameters within the uniform priors of the paper
  ($0.10 < \omega_{\rm cdm} < 0.15$, $0.018 < \omega_b < 0.026$, $2 < \ln 10^{10}A_s < 4$, $0.8 < n_s < 1.2$,
  $0.02 < \tau < 0.08$);
- is spatially flat;
- for every combination except `cmb_desi`, predicts the growth of structure and CMB lensing from $H(z)$ through general
  relativity, because the 3x2pt and RSD data constrain the expansion history partly through growth. `cmb_desi` uses
  distances only, and `baseline_free_growth` takes the growth history from the model instead. In all posteriors the
  3x2pt and RSD predictions use the linear matter power spectrum and the lensing kernels of general relativity.

The model sets $H(z)$ at all nodes up to $z = 20$ (with free growth, also $D(z)$). Above the highest BAO redshift,
$z = 2.33$, the data constrain the expansion history mainly through the distance to last scattering, i.e. through the
integral of $1/H$ rather than its redshift dependence, so a model is constrained there by how much its distance between
$z = 2.33$ and recombination differs from that of $\Lambda$CDM.

`Posterior(name, low_z_only=True)` uses only the 30 nodes below $z = 2.5$ (with a density estimate refitted to
them, `data/flows_lowz/`). The expansion history above $z = 2.5$ is then the one allowed by the GP prior of the
reconstruction rather than the model's, so the model is constrained only by the data at $z < 2.5$. Comparing the two
shows how much of a model's constraint comes from the expansion history above the BAO redshifts. For CPL this is
large: see the validation below.

## Validation

`scripts/validate_cpl.py` projects every posterior onto CPL and compares with a direct CPL fit, i.e. CPL sampled in the
full likelihood of the same data (medians and 68% intervals; $w_p = w_0 + (1-a_p)\,w_a$ at the pivot of the projection,
for both):

| posterior | | projection | projection, $z < 2.5$ only | direct CPL fit | injected |
|---|---|---|---|---|---|
| `baseline` | $w_0$ | $-0.495^{+0.216}_{-0.158}$ | $-0.652^{+0.189}_{-0.210}$ | $-0.468^{+0.222}_{-0.204}$ |  |
|  | $w_a$ | $-1.565^{+0.435}_{-0.659}$ | $-1.048^{+0.651}_{-0.559}$ | $-1.657^{+0.585}_{-0.662}$ |  |
|  | $w_p$ ($z_p$ = 0.48) | $-1.011^{+0.040}_{-0.042}$ |  | $-1.011^{+0.042}_{-0.042}$ |  |
| `baseline_pantheonplus` | $w_0$ | $-0.825^{+0.063}_{-0.062}$ | $-0.890^{+0.058}_{-0.051}$ | $-0.833^{+0.057}_{-0.055}$ |  |
|  | $w_a$ | $-0.673^{+0.243}_{-0.247}$ | $-0.324^{+0.199}_{-0.244}$ | $-0.650^{+0.207}_{-0.220}$ |  |
|  | $w_p$ ($z_p$ = 0.31) | $-0.986^{+0.026}_{-0.025}$ |  | $-0.988^{+0.024}_{-0.025}$ |  |
| `baseline_desdovekie` | $w_0$ | $-0.781^{+0.053}_{-0.061}$ | $-0.855^{+0.066}_{-0.059}$ | $-0.799^{+0.057}_{-0.057}$ |  |
|  | $w_a$ | $-0.851^{+0.250}_{-0.215}$ | $-0.464^{+0.245}_{-0.292}$ | $-0.766^{+0.219}_{-0.232}$ |  |
|  | $w_p$ ($z_p$ = 0.30) | $-0.977^{+0.022}_{-0.021}$ |  | $-0.976^{+0.023}_{-0.023}$ |  |
| `baseline_union31` | $w_0$ | $-0.707^{+0.077}_{-0.087}$ | $-0.777^{+0.110}_{-0.107}$ | $-0.733^{+0.084}_{-0.081}$ |  |
|  | $w_a$ | $-1.038^{+0.301}_{-0.253}$ | $-0.706^{+0.386}_{-0.411}$ | $-0.946^{+0.275}_{-0.292}$ |  |
|  | $w_p$ ($z_p$ = 0.38) | $-0.993^{+0.029}_{-0.030}$ |  | $-0.996^{+0.030}_{-0.030}$ |  |
| `cmb_desi` | $w_0$ | $-0.406^{+0.294}_{-0.212}$ | $-0.502^{+0.225}_{-0.276}$ | $-0.460^{+0.254}_{-0.233}$ |  |
|  | $w_a$ | $-1.710^{+0.590}_{-0.916}$ | $-1.456^{+0.823}_{-0.642}$ | $-1.582^{+0.665}_{-0.761}$ |  |
|  | $w_p$ ($z_p$ = 0.48) | $-0.972^{+0.039}_{-0.041}$ |  | $-0.979^{+0.045}_{-0.046}$ |  |
| `baseline_free_growth` | $w_0$ | $-0.436^{+0.223}_{-0.177}$ | $-0.504^{+0.186}_{-0.213}$ | $-0.468^{+0.222}_{-0.204}$ |  |
|  | $w_a$ | $-1.743^{+0.497}_{-0.684}$ | $-1.527^{+0.632}_{-0.563}$ | $-1.657^{+0.585}_{-0.662}$ |  |
|  | $w_p$ ($z_p$ = 0.49) | $-1.013^{+0.043}_{-0.045}$ |  | $-1.014^{+0.042}_{-0.042}$ |  |
| `mock_cpl` | $w_0$ | $-0.400^{+0.052}_{-0.050}$ | $-0.397^{+0.055}_{-0.054}$ | $-0.396^{+0.055}_{-0.053}$ | -0.40 |
|  | $w_a$ | $-1.608^{+0.190}_{-0.197}$ | $-1.629^{+0.214}_{-0.216}$ | $-1.621^{+0.197}_{-0.205}$ | -1.60 |
|  | $w_p$ ($z_p$ = 0.31) | $-0.781^{+0.025}_{-0.024}$ |  | $-0.781^{+0.023}_{-0.023}$ | -0.78 |

For the mock, the projection recovers the injected cosmology and agrees with the direct fit. For the data, the
posterior means of the projection differ from those of the direct fit by at most 0.3 standard deviations (of the
direct fit) in $w_0$ and $w_a$ and 0.15 in $w_p$, and the 68% intervals agree in width to within 15%.

With only the nodes below $z = 2.5$, the projection of the data moves towards $\Lambda$CDM along the $w_0$--$w_a$
degeneracy: $w_a$ shifts by up to 1.0 standard deviations without supernovae and 1.5 with them, and $w_p$ by up to
0.6. The model then no longer sets the expansion history above $z = 2.5$, and the reconstruction there is not CPL. The mock does not show this, because there the
reconstruction is CPL at all redshifts.

## Files

- `data/posteriors/<name>.npz`: samples `A` (n x 34) and `theta` (n x 5), `weights`, `z_nodes`, `H_fid` (km/s/Mpc),
  the priors on `theta` and the GP prior settings. The chains with 3x2pt were sampled with ACT lensing bandpowers
  $8 \leq L \leq 339$; their `weights` apply the $L \geq 40$ cut of the paper by importance sampling (effective sample
  fraction 0.97). Elsewhere the weights are 1. `baseline_free_growth` also has `A_D` (n x 34),
  $\ln[D(z_i)/D_{\rm fid}(z_i)]$ at `z_nodes_D`, and `D_fid`.
- `data/flows/<name>.*`: the density estimate (whitening and five flows, `flowjax` 19.1.0). Refit with
  `python scripts/train_flows.py <name>`. `data/flows_lowz/<name>.*`: the same on the 30 nodes below $z = 2.5$
  (`python scripts/train_flows.py --low-z <name>`).
- `data/direct_cpl/<name>.npz`: direct CPL fits to the same data, for comparison.
- `scripts/make_release_data.py`: how the files were made from the chains of the paper (runs only where the chains are).

## Citation

```bibtex
TODO
```
