"""Write the released posteriors from the chains of the paper.

This script documents how the files in data/ were made. It reads the private chains of the analysis and therefore
only runs on the cluster where they live; users of the repository do not need it.

For every data combination it stores, per posterior sample, the 34 node amplitudes A_i = ln[H(z_i)/H_fid(z_i)] up to
z = 20 (30 below z_break = 2.5 and 4 above) and the five early-Universe parameters, together with the node redshifts, H_fid at the nodes and the settings
of the GP prior. The chains with 3x2pt were sampled with ACT DR6 lensing bandpowers 8 <= L <= 339; the paper uses
40 <= L <= 339. Their samples carry importance weights exp[ln L_3x2pt(L >= 40) - ln L_3x2pt(L >= 8)], evaluated at
every sample by paper_plots/tables/gof_replay.py of the analysis repository. The direct CPL fits are stored the same way.

    python scripts/make_release_data.py
"""
import os
import sys

import numpy as np

MI = "/cluster/work/refregier/alexree/mi_project"
sys.path.insert(0, f"{MI}/scripts")
import neutrino_model as NUM                                   # noqa: E402
from gp_chain_notebook_utils import gp_nodes                   # noqa: E402

CHAINS = f"{MI}/outputs/paper_mnu006"
REPLAY = f"{MI}/paper_plots/cache/gof"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

THETA = ["omega_cdm", "omega_b", "ln10^{10}A_s", "n_s", "tau"]
THETA_PRIOR = {"omega_cdm": (0.10, 0.15), "omega_b": (0.018, 0.026), "ln10^{10}A_s": (2.0, 4.0),
               "n_s": (0.80, 1.20), "tau": (0.02, 0.08)}          # uniform priors of the reconstruction (Table 2)
H_FID = dict(h=0.67, omega_cdm=0.12, omega_b=0.02)               # LCDM reference of the GP mean
N_LOW, N_HIGH, Z_BREAK = 30, 4, 2.5

# name: (description, GP chain, direct CPL chain, replay key for the L >= 40 weights or None)
RELEASE = {
    "cmb_desi": ("CMB + DESI DR2 BAO",
                 "gp_real/gp_mini6_real_bao_se_ig0p15_2p5_mb4sb0p05_idx0.npy",
                 "direct_cpl/cpl_direct_real_bao_ltmplanck_rsdfix_idx0.npy", None),
    "baseline": ("CMB + DESI DR2 BAO + 3x2pt + RSD",
                 "gp_real/gp_mini6_real_bao_5x2pt_rsd_se_ig0p15_2p5_mb4sb0p05_idx0.npy",
                 "direct_cpl/cpl_direct_real_bao_5x2pt_rsd_ltmplanck_rsdfix_idx0.npy", "bao_5x2pt_rsd_L40"),
    "baseline_pantheonplus": ("CMB + DESI DR2 BAO + 3x2pt + RSD + Pantheon+",
                              "gp_real/gp_mini6_real_bao_5x2pt_rsd_sn_se_ig0p15_2p5_mb4sb0p05_idx0.npy",
                              "direct_cpl/cpl_direct_real_bao_5x2pt_sn_rsd_ltmplanck_idx0.npy", "bao_5x2pt_rsd_sn_L40"),
    "baseline_desdovekie": ("CMB + DESI DR2 BAO + 3x2pt + RSD + DES-Dovekie",
                            "gp_real/gp_mini6_real_bao_5x2pt_rsd_dovekie_se_ig0p15_2p5_mb4sb0p05_idx0.npy",
                            "direct_cpl/cpl_direct_real_bao_5x2pt_rsd_dovekie_ltmplanck_rsdfix_idx0.npy",
                            "bao_5x2pt_rsd_dovekie_L40"),
    "baseline_union31": ("CMB + DESI DR2 BAO + 3x2pt + RSD + Union3.1",
                         "gp_real/gp_mini6_real_bao_5x2pt_rsd_union31_se_ig0p15_2p5_mb4sb0p05_idx0.npy",
                         "direct_cpl/cpl_direct_real_bao_5x2pt_rsd_union31_ltmplanck_rsdfix_idx0.npy",
                         "bao_5x2pt_rsd_union31_L40"),
    "mock_cpl": ("Noiseless CPL mock (w0 = -0.4, wa = -1.6) of CMB + DESI DR2 BAO + 3x2pt + RSD + Pantheon+",
                 "mocks/gp_mini6_mock_bao_5x2pt_sn_rsd_se_ig0p15_2p5_mb4sb0p05_mockcov_idx0.npy",
                 "mocks/cpl_direct_mock_bao_5x2pt_rsd_sn_ltmplanck_mockcov_idx0.npy", None),
}
# free growth: the growth history is a second GP instead of the GR prediction from H(z)
FREE_GROWTH = {
    "baseline_free_growth": ("CMB + DESI DR2 BAO + 3x2pt + RSD, growth free",
                             "gp_free_growth/gp_mini6_real_bao_5x2pt_rsd_freed_se_ig0p15_2p5_mb4sb0p05_idx0.npy",
                             "direct_cpl/cpl_direct_real_bao_5x2pt_rsd_ltmplanck_rsdfix_idx0.npy",
                             "bao_5x2pt_rsd_freed_L40_gp", "bao_5x2pt_rsd_L40_cpl"),
}
MOCK_TRUTH = dict(w0=-0.40, wa=-1.60, h=0.67, omega_cdm=0.12, omega_b=0.02, ln10As=3.044, n_s=0.99, tau=0.055)


def first(ch, key):
    return float(np.asarray(ch[key]).ravel()[0])


def lensing_weights(chain_path, key):
    """exp[ln L_3x2pt(L >= 40) - ln L_3x2pt(L >= 8)] at every sample of the chain (normalised to mean 1)."""
    if key is None:
        return None
    new = np.load(f"{REPLAY}/replay_{key}_all_idx0.npy", allow_pickle=True).item()
    assert os.path.realpath(str(new["chain"])) == os.path.realpath(chain_path), (new["chain"], chain_path)
    ch = np.load(chain_path, allow_pickle=True).item()
    old = {k: np.asarray(ch[f"lkl_{k}_value"], float) for k in ("planck", "bao", "lss", "rsd", "sn")}
    lss = np.asarray(new["lkl_lss_value"], float)
    assert len(lss) == len(old["lss"])
    sd = np.std(np.asarray(ch["lkl_total"], float))
    for k in ("planck", "bao", "rsd", "sn"):                     # the unchanged terms must be reproduced
        d = np.std(np.asarray(new[f"lkl_{k}_value"], float) - old[k]) / sd
        assert d < 0.05, (key, k, d)
    lw = lss - old["lss"]
    w = np.exp(lw - lw.max())
    return w / w.mean()


def main():
    nodes = gp_nodes(n_low=N_LOW, n_high=N_HIGH, z_break=Z_BREAK)
    z_nodes = nodes["z_gp"]                                         # all 34 nodes, up to z = 20
    assert len(z_nodes) == N_LOW + N_HIGH and np.sum(z_nodes < Z_BREAK) == N_LOW and np.isclose(z_nodes.max(), 20.0)
    H_fid = NUM.C_KMS * NUM.H_cpl_1overMpc(z_nodes, H_FID["omega_cdm"], H_FID["omega_b"], H_FID["h"])

    os.makedirs(f"{OUT}/posteriors", exist_ok=True)
    os.makedirs(f"{OUT}/direct_cpl", exist_ok=True)
    for name, (label, gp_file, cpl_file, key) in RELEASE.items():
        path = f"{CHAINS}/{gp_file}"
        ch = np.load(path, allow_pickle=True).item()
        A = np.asarray(ch["A_nodes_H"], float)
        assert A.shape[1] == len(z_nodes)
        theta = np.column_stack([np.asarray(ch[k], float) for k in THETA])
        w = lensing_weights(path, key and f"{key}_gp")
        w = np.ones(len(A)) if w is None else w
        gp = dict(gp_kernel="squared exponential (Gibbs)", gp_sigma=first(ch, "gp_sigma_H"),
                  gp_ell_high=first(ch, "gp_ell_H_high"), gp_mean_basis_n=int(first(ch, "gp_mean_basis")),
                  gp_mean_basis_sigma=first(ch, "gp_mean_basis_sigma"),
                  gp_ell_prior_alpha=first(ch, "gp_ell_low_prior_p1"), gp_ell_prior_rate=first(ch, "gp_ell_low_prior_p2"),
                  gp_z_min=0.01, gp_z_break=Z_BREAK, gp_taper_k=4.0)
        assert first(ch, "gp_kernel_code") == 1 and first(ch, "gp_ell_low_prior_kind") == 1
        assert first(ch, "gp_mean_basis_bounded") == 0
        extra = {f"truth_{k}": v for k, v in MOCK_TRUTH.items()} if name.startswith("mock") else {}
        np.savez_compressed(
            f"{OUT}/posteriors/{name}.npz", label=label, A=A.astype(np.float32), theta=theta.astype(np.float32), weights=w.astype(np.float32), z_nodes=z_nodes, H_fid=H_fid,
            theta_names=np.array(THETA), theta_lo=np.array([THETA_PRIOR[k][0] for k in THETA]),
            theta_hi=np.array([THETA_PRIOR[k][1] for k in THETA]), **gp, **extra)
        ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
        print(f"{name:24s} {len(A):6d} samples  effective fraction {ess:.3f}  <- {gp_file}")

        c = np.load(f"{CHAINS}/{cpl_file}", allow_pickle=True).item()
        wc = lensing_weights(f"{CHAINS}/{cpl_file}", key and f"{key}_cpl")
        cols = {k: np.asarray(c[k], float) for k in ("w0", "wa", "h", "omega_cdm", "omega_b")}
        n = len(cols["w0"])
        wc = np.ones(n) if wc is None else wc
        keep = slice(None, None, max(1, n // 20000))                 # thin to ~2e4 samples
        np.savez_compressed(f"{OUT}/direct_cpl/{name}.npz", label=label, weights=wc[keep].astype(np.float32),
                            **{k: v[keep].astype(np.float32) for k, v in cols.items()})
        print(f"{'':24s} direct CPL: {len(wc[keep])} samples <- {cpl_file}")
    free_growth(nodes, z_nodes, H_fid)


def growth_fiducial(ch, z_out):
    """D_fid(z) / D_fid(0) of the analysis (CLASS, fiducial LCDM) at z_out, from the chain's own D_z / exp(A_z_D)."""
    from scipy.interpolate import CubicSpline
    sys.path.insert(0, f"{MI}/scripts")
    from gp_chain_notebook_utils import z_grids_for_chain
    z = z_grids_for_chain(ch)["z_array"]
    D = np.asarray(ch["D_z"][0], float) / np.exp(np.asarray(ch["A_z_D"][0], float))
    assert np.allclose(np.asarray(ch["D_z"][-1], float) / np.exp(np.asarray(ch["A_z_D"][-1], float)), D, rtol=1e-12)
    return CubicSpline(np.log1p(z), D)(np.log1p(z_out))


def free_growth(nodes, z_nodes, H_fid):
    for name, (label, gp_file, cpl_file, key, cpl_key) in FREE_GROWTH.items():
        path = f"{CHAINS}/{gp_file}"
        ch = np.load(path, allow_pickle=True).item()
        A = np.asarray(ch["A_nodes_H"], float)
        assert A.shape[1] == len(z_nodes)
        A_D = np.asarray(ch["A_nodes_D"], float)                     # all 34 nodes: D(20)/D(0) sets the amplitude
        theta = np.column_stack([np.asarray(ch[k], float) for k in THETA])
        w = lensing_weights(path, key)
        for k in ("gp_sigma_D", "gp_ell_D_high"):
            assert first(ch, k) == first(ch, k.replace("_D", "_H"))  # same GP settings as the expansion history
        z_D = nodes["z_gp"]
        np.savez_compressed(
            f"{OUT}/posteriors/{name}.npz", label=label, A=A.astype(np.float32), A_D=A_D.astype(np.float32),
            theta=theta.astype(np.float32), weights=w.astype(np.float32), z_nodes=z_nodes, H_fid=H_fid,
            z_nodes_D=z_D, D_fid=growth_fiducial(ch, z_D), theta_names=np.array(THETA),
            theta_lo=np.array([THETA_PRIOR[k][0] for k in THETA]), theta_hi=np.array([THETA_PRIOR[k][1] for k in THETA]),
            **gp_settings(ch))
        ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
        print(f"{name:24s} {len(A):6d} samples  effective fraction {ess:.3f}  <- {gp_file}")
        c = np.load(f"{CHAINS}/{cpl_file}", allow_pickle=True).item()
        wc = lensing_weights(f"{CHAINS}/{cpl_file}", cpl_key)
        cols = {k: np.asarray(c[k], float) for k in ("w0", "wa", "h", "omega_cdm", "omega_b")}
        keep = slice(None, None, max(1, len(wc) // 20000))
        np.savez_compressed(f"{OUT}/direct_cpl/{name}.npz", label=label + " (direct CPL fit with GR growth)",
                            weights=wc[keep].astype(np.float32), **{k: v[keep].astype(np.float32) for k, v in cols.items()})


def gp_settings(ch):
    assert first(ch, "gp_kernel_code") == 1 and first(ch, "gp_ell_low_prior_kind") == 1
    assert first(ch, "gp_mean_basis_bounded") == 0
    return dict(gp_kernel="squared exponential (Gibbs)", gp_sigma=first(ch, "gp_sigma_H"),
                gp_ell_high=first(ch, "gp_ell_H_high"), gp_mean_basis_n=int(first(ch, "gp_mean_basis")),
                gp_mean_basis_sigma=first(ch, "gp_mean_basis_sigma"),
                gp_ell_prior_alpha=first(ch, "gp_ell_low_prior_p1"), gp_ell_prior_rate=first(ch, "gp_ell_low_prior_p2"),
                gp_z_min=0.01, gp_z_break=Z_BREAK, gp_taper_k=4.0)


if __name__ == "__main__":
    main()
