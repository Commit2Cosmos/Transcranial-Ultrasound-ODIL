"""Scratch for #131, tier 0 (JBP §8): dense joint Hessian spectra on #96's
28^2 grid (20^2 interior + PML 4), float64, 40 kHz, under each candidate M.

The Hessian is autograd's exact Hessian of the production objective in
``(u_tilde_re, u_tilde_im, z_m)`` (second-order terms included where r != 0).
Each M is a dense real matrix on those coordinates; eigenvalues of M^T H M
are reported divided by 2a, the wavefield bulk at c0 under A(c0)^-1.

    uv run python research/scratch/tier0.py N_TR [states]

Prints JSON lines.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import jsm  # noqa: E402
from conftest import F0, make_band, make_geometry, make_grid, make_model, make_source  # noqa: E402

from odil_wave import FrequencySelection, HelmholtzSolver, VelocityModel, Wavefield  # noqa: E402
from odil_wave.optimisation import JointFreqODIL  # noqa: E402

torch.set_default_dtype(torch.float64)


def ring_model(g, c_ring=3000.0, r_in=8e-3, r_out=12e-3):
    cx, cy = g.interior_center
    X, Y = torch.meshgrid(g.x, g.y, indexing="ij")
    r = torch.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    c = torch.full(g.shape, 1500.0)
    c[(r >= r_in) & (r <= r_out)] = c_ring
    return VelocityModel.from_field(g, c)


def problem(n_int=20, pml=4, n_tr=4, truth="overdensity", precond="none", n_iter=1):
    """(opt at c0 warm start, u_true, c_true full, grid)."""
    ext = 0.05
    kw = dict(
        interior_shape=(n_int, n_int),
        interior_extent=((0, ext), (0, ext)),
        pml_width=pml,
    )
    if truth == "ring":
        kw.update(c_min=1300.0, c_max=3100.0)
    g = make_grid(**kw)
    fs = FrequencySelection.from_frequencies(g, [F0])
    geom = make_geometry(g, make_source(g), fs, n_transducers=n_tr)
    tm = (
        ring_model(g)
        if truth == "ring"
        else make_model(g, "overdensity", contrast=120.0, radius=0.012)
    )
    observed = HelmholtzSolver(
        Wavefield(g, fs, velocity_model=tm), geom, space_order=2, damping_scale=1.0
    ).solve(verbose=False)
    band = make_band(geom, make_model(g), observed)
    opt = JointFreqODIL(
        band,
        n_iter=n_iter,
        pde_weight=1.0,
        data_weight=1.0,
        reg_weight=0.0,
        regulariser=None,
        log_every=n_iter,
        model_preconditioner=precond,
    )
    u_true = torch.stack([w.amplitude for w in observed]).detach()
    return opt, u_true, tm.c.detach(), g


def hessian(opt, ut, z):
    """Exact real Hessian of Phi in x = (ut_re, ut_im, z)."""
    shp = ut.shape
    n = ut.numel()

    def f(x):
        u = torch.complex(x[:n].view(shp), x[n : 2 * n].view(shp)) * opt.u_ref
        pde, data, reg, _ = opt._terms_of_u(u, x[2 * n :].view(z.shape))  # noqa: SLF001
        return opt._loss(pde, data, reg)  # noqa: SLF001

    x0 = torch.cat([ut.real.flatten(), ut.imag.flatten(), z.flatten()]).detach()
    H = torch.autograd.functional.hessian(f, x0, vectorize=True)
    return 0.5 * (H + H.T).numpy(), int(2 * n)


def gn_hessian(opt, ut, z):
    """Gauss-Newton 2 J^T J in the same coordinates."""
    shp = ut.shape
    n = ut.numel()
    a_p = opt.pde_weight * opt.pde_node_factor / (2 * ut.numel())
    a_d = opt.data_weight / (2 * opt._obs_traces.numel())  # noqa: SLF001

    def R(x):
        u = torch.complex(x[:n].view(shp), x[n : 2 * n].view(shp)) * opt.u_ref
        rp, rd = opt._residuals_of_u(u, x[2 * n :].view(z.shape))  # noqa: SLF001
        rp = rp / opt.pde_scale * a_p**0.5
        rd = rd / opt.data_scale * a_d**0.5
        return torch.cat(
            [rp.real.flatten(), rp.imag.flatten(), rd.real.flatten(), rd.imag.flatten()]
        )

    x0 = torch.cat([ut.real.flatten(), ut.imag.flatten(), z.flatten()]).detach()
    J = torch.autograd.functional.jacobian(R, x0, vectorize=True)
    return (2 * J.T @ J).numpy()


def real_pair(Bs):
    """Real matrix of the block-diagonal complex map (one block per shot) on
    (re all shots, im all shots)."""
    Bc = sla.block_diag(*Bs)
    return np.block([[Bc.real, -Bc.imag], [Bc.imag, Bc.real]])


def shot_B(st, A0, shift=0.0, wood=False):
    """Per-shot complex B = |lam| C^-1 [(I + tau Z^H Z)^-1/2]."""
    N = A0.shape[0]
    C = A0.toarray() + 1j * shift * st.lam * np.eye(N)
    Ci = np.linalg.inv(C)
    out = []
    for s in range(len(st.tau)):
        B = st.lam * Ci
        if wood:
            p = st.tr_flat[st.rec[s]]
            Z = Ci[p] * st.lam / st.lam  # P C^-1 (|lam| B normalisation cancels)
            U, sv, Vh = np.linalg.svd(Z, full_matrices=False)
            fac = (1 + st.tau[s] * sv**2) ** -0.5 - 1
            B = B @ (np.eye(N) + (Vh.conj().T * fac) @ Vh)
        out.append(B)
    return out


def shear(Hr, nu, Bw, s_vec):
    """Exact shear at reference Hessian Hr: [[Bw, -Huu^-1 Huz diag(s)], [0, s]]."""
    Huu = Hr[:nu, :nu]
    Huz = Hr[:nu, nu:]
    X = np.linalg.solve(Huu, Huz * s_vec[None, :])
    nz = len(s_vec)
    M = np.zeros((nu + nz, nu + nz))
    M[:nu, :nu] = Bw
    M[:nu, nu:] = -X
    M[nu:, nu:] = np.diag(s_vec)
    return M


def schur_dense(H, nu):
    Huu, Huz, Hzz = H[:nu, :nu], H[:nu, nu:], H[nu:, nu:]
    return Hzz - Huz.T @ np.linalg.solve(Huu, Huz)


def band_errors(ev_n, coef, null_rel=1e-11):
    """Shares of the error's energy (in M coordinates) by eigenvalue decade."""
    tot = coef.sum()
    mx = ev_n.max()
    out = {"null": float(coef[ev_n <= null_rel * mx].sum() / tot)}
    edges = [-np.inf, 1e-6, 1e-4, 1e-2, 0.5, 2, 1e2, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ev_n > max(lo, null_rel * mx)) & (ev_n <= hi)
        out[f"({lo:g},{hi:g}]"] = float(coef[sel].sum() / tot)
    return out


def run_case(opt0, u_true, c_true, g, case, precond, n_iter=200):
    """Iterate of #93 case 2 (c = truth, u = warm start) or 3 (u = truth, c = c0)."""
    from conftest import make_band as mb

    geom = opt0.geometry
    band = opt0.band
    if case == 2:
        band2 = mb(geom, VelocityModel.from_field(g, c_true), band.true_wavefields)
        band2.u_init = band.u_init.clone()  # warm start on c0
    else:
        band2 = mb(geom, opt0.vm_in, band.true_wavefields)
        band2.u_init = u_true.to(band2.u_init.dtype)
    opt = JointFreqODIL(
        band2,
        n_iter=n_iter,
        pde_weight=1.0,
        data_weight=1.0,
        reg_weight=0.0,
        regulariser=None,
        log_every=n_iter,
        model_preconditioner=precond,
    )
    sol = opt.minimise()
    return sol.u.detach(), sol.params[2].detach()


def main(n_tr=4, only=None):
    t_all = time.perf_counter()
    sl = None
    for truth in ("overdensity", "ring"):
        opt, u_true, c_true, g = problem(n_tr=n_tr, truth=truth, precond="pde_diagonal")
        sl = g.interior_slice
        st = jsm.Setting.of(opt)
        twoa = 2 * st.a
        z0 = opt.init_params()[2]
        z_true = opt.latent.z_of_c(c_true[sl])
        ut0 = opt.u_seed / opt.u_ref
        uts = u_true.to(opt.cdtype) / opt.u_ref
        c0_full = opt.c_full_of_z(z0)
        A0 = st.A(c0_full)

        # ---- closed form vs autograd at the warm start -------------------- #
        H0, nu = hessian(opt, ut0, z0)
        S_cf, Hzz_cf, W0, _ = st.schur(st.u_tilde(opt.u_seed), c0_full, z0)
        S_ad = schur_dense(H0, nu)
        chk = dict(
            truth=truth,
            n_tr=n_tr,
            check="closed_form_vs_autograd",
            S_relerr=float(np.linalg.norm(S_cf - S_ad) / np.linalg.norm(S_ad)),
            Hzz_relerr=float(
                np.linalg.norm(Hzz_cf - np.diag(H0[nu:, nu:])) / np.linalg.norm(Hzz_cf)
            ),
            Huu_bulk_over_2a=float(np.median(np.diag(H0[:nu, :nu])) / twoa),
        )
        print(json.dumps(chk), flush=True)

        # ---- states --------------------------------------------------------- #
        states = {"a_c0": (ut0, z0), "b_truth": (uts, z_true)}
        if truth == "overdensity":
            for case in (2, 3):
                for pc in ("none", "pde_diagonal"):
                    u_it, z_it = run_case(opt, u_true, c_true, g, case, pc)
                    states[f"d_case{case}_{pc}"] = (
                        u_it.to(opt.cdtype) / opt.u_ref,
                        z_it,
                    )
        if only:
            states = {k: v for k, v in states.items() if k in only}

        # ---- M's built at c0 (as the solver would) ------------------------- #
        # pde_diagonal as paired with initial_model: target 2a (the opt here
        # has wavefield "none", whose target is the median column norm).
        s_prod = opt.model_precond.scale.flatten().numpy()
        Hzz0 = np.diag(H0)[nu:]
        s_prod = s_prod * np.sqrt(twoa / np.median(s_prod**2 * Hzz0))
        Bw_now = real_pair(shot_B(st, A0))
        Bw_wood = real_pair(shot_B(st, A0, wood=True))
        S_ref = S_ad
        s_diagS = np.sqrt(twoa / np.clip(np.diag(S_ref), 1e-300, None))
        Ms = {
            "bd_now": sla.block_diag(Bw_now, np.diag(s_prod)),
            "bd_wood": sla.block_diag(Bw_wood, np.diag(s_prod)),
            "bd_shift+0.1": sla.block_diag(
                real_pair(shot_B(st, A0, 0.1)), np.diag(s_prod)
            ),
            "bd_shift-0.1": sla.block_diag(
                real_pair(shot_B(st, A0, -0.1)), np.diag(s_prod)
            ),
            "bd_shift+0.2": sla.block_diag(
                real_pair(shot_B(st, A0, 0.2)), np.diag(s_prod)
            ),
            "shear_Hzz": shear(H0, nu, Bw_now, s_prod),
            "shear_diagS": shear(H0, nu, Bw_now, s_diagS),
            "shear_diagS_wood": shear(H0, nu, Bw_wood, s_diagS),
        }
        del Bw_now, Bw_wood

        for name, (ut, z) in states.items():
            t0 = time.perf_counter()
            H, _ = hessian(opt, ut, z)
            c_full = opt.c_full_of_z(z)
            k = (c_full / opt.c0) ** 2
            k0 = (c0_full / opt.c0) ** 2
            moved = int((~torch.isclose(k, k0, rtol=1e-12, atol=0)).sum())
            # Schur and the model error split (GN and exact).
            S = schur_dense(H, nu)
            Hgn = gn_hessian(opt, ut, z)
            S_gn = schur_dense(Hgn, nu)
            dz = (z - z_true).flatten().numpy()
            row = dict(
                truth=truth,
                n_tr=n_tr,
                state=name,
                moved_full_cells=moved,
                n_unknowns=int(H.shape[0]),
                mu=jsm.summarise_mu(jsm.mu_spectrum(S_gn, np.diag(Hgn)[nu:])),
                S_exact_min_eig_over_max=float(
                    sla.eigvalsh(S, driver="evd")[0] / sla.eigvalsh(S, driver="evd")[-1]
                ),
            )
            # Rank of A(c) A0^-1 - I.
            Ac = st.A(c_full).toarray()
            dA = Ac @ np.linalg.inv(A0.toarray()) - np.eye(Ac.shape[0])
            sv = np.linalg.svd(dA, compute_uv=False)
            row["rank_AcA0inv_minus_I"] = int((sv > 1e-8).sum())
            row["raw"] = jsm.summarise_eigs(sla.eigvalsh(H, driver="evd"))
            for mname, M in Ms.items():
                Hm = M.T @ H @ M / twoa
                Hm = 0.5 * (Hm + Hm.T)
                if name.startswith("d_") and mname in (
                    "bd_now",
                    "shear_diagS",
                    "bd_wood",
                ):
                    ev, V = sla.eigh(Hm, driver="evd")
                    e = np.concatenate(
                        [
                            (ut - uts).real.flatten().numpy(),
                            (ut - uts).imag.flatten().numpy(),
                            dz,
                        ]
                    )
                    coef = (V.T @ np.linalg.solve(M, e)) ** 2
                    row[mname] = jsm.summarise_eigs(ev)
                    row[mname]["error_by_eig"] = band_errors(ev, coef)
                else:
                    row[mname] = jsm.summarise_eigs(sla.eigvalsh(Hm, driver="evd"))
            # Model-error split over S's eigenvectors (z metric and H_zz metric).
            if name.startswith("d_"):
                evS, VS = sla.eigh(S_gn)
                cz = (VS.T @ dz) ** 2
                d = np.diag(Hgn)[nu:]
                mu, Wm = sla.eigh(S_gn / np.sqrt(d)[:, None] / np.sqrt(d)[None, :])
                cw = (Wm.T @ (np.sqrt(d) * dz)) ** 2
                row["dz_split"] = {
                    f"z_metric_eig_rel_gt_{t:g}": float(
                        cz[evS > t * evS.max()].sum() / cz.sum()
                    )
                    for t in (1e-2, 1e-4, 1e-6, 1e-10)
                } | {
                    f"Hzz_metric_mu_gt_{t:g}": float(cw[mu > t].sum() / cw.sum())
                    for t in (1e-2, 1e-4, 1e-6, 1e-10)
                }
                row["z_err_rel"] = float(
                    np.linalg.norm(dz) / np.linalg.norm(z_true.numpy())
                )
                cc = opt.latent.c_of_z(z)
                row["c_err_rel"] = float((cc - c_true[sl]).norm() / c_true[sl].norm())
                row["u_err_rel_interior"] = float(
                    (ut - uts)[..., sl[0], sl[1]].norm() / uts[..., sl[0], sl[1]].norm()
                )
            row["wall_s"] = round(time.perf_counter() - t0, 1)
            print(json.dumps(row), flush=True)
    print(json.dumps(dict(done=True, wall_s=round(time.perf_counter() - t_all, 1))))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 4, set(a[1].split(",")) if len(a) > 1 else None)
