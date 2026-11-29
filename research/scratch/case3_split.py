"""Scratch for #131 / #98: range(S) / null(S) split of the case-3 model error.

Case 3 of #93 on the unit problem (``truth_problem`` of tests/test_joint_odil.py:
overdensity +120 m/s, r = 12 mm, 40 kHz, 8 transducers, 20^2 + PML 12,
float64, inverse crime, regulariser off, w_p = w_d = 1): the warm start is
replaced by the true wavefield, the initial model is homogeneous. Runs the
joint solve with ``model_preconditioner`` none and pde_diagonal, and at each
checkpoint splits ``c - c_true`` over the eigenvectors of the model block's
Gauss-Newton Schur complement S (in c, interior cells), built from dense
per-shot Jacobians of the production residuals.

    uv run python research/scratch/case3_split.py [seam] [max_iter]

seam: ``unit`` (default) or ``e2e`` (configs/checks/tiny.yaml). Prints JSON lines.
"""

import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))

from conftest import (  # noqa: E402
    F0,
    TINY_RUN_CONFIG,
    make_band,
    make_geometry,
    make_grid,
    make_model,
    make_source,
)

from odil_wave import FrequencySelection, HelmholtzSolver, Wavefield  # noqa: E402
from odil_wave.experiment import deep_merge, resolve_config  # noqa: E402
from odil_wave.experiment.problem import build_problem  # noqa: E402
from odil_wave.experiment.runner import build_optimiser  # noqa: E402
from odil_wave.optimisation import JointFreqODIL  # noqa: E402

THRESHOLDS = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)


def rel(x, ref):
    return float(torch.linalg.vector_norm(x - ref) / torch.linalg.vector_norm(ref))


def unit_setup(precond, n_iter):
    g = make_grid()
    fs = FrequencySelection.from_frequencies(g, [F0])
    geom = make_geometry(g, make_source(g), fs)
    truth = make_model(g, "overdensity", contrast=120.0, radius=0.012)
    observed = HelmholtzSolver(
        Wavefield(g, fs, velocity_model=truth), geom, space_order=2, damping_scale=1.0
    ).solve(verbose=False)
    band = make_band(geom, make_model(g), observed)
    u_true = torch.stack([w.amplitude for w in band.true_wavefields]).detach()
    band.u_init = u_true.to(band.u_init.dtype)
    opt = JointFreqODIL(
        band,
        n_iter=n_iter,
        inner_max_iter=20,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        lbfgs_lr=1.0,
        pde_weight=1.0,
        data_weight=1.0,
        reg_weight=0.0,
        log_every=1,
        verbose=False,
        model_preconditioner=precond,
        wavefield_preconditioner="none",
        regulariser=None,
    )
    return opt, u_true, truth.c[g.interior_slice].detach()


def e2e_setup(precond, n_iter):
    cfg = resolve_config(
        deep_merge(
            TINY_RUN_CONFIG,
            {
                "loss": {"weights": {"pde": 1.0, "data": 1.0, "reg": 0.0}},
                "optimiser": {
                    "n_iter": n_iter,
                    "log_every": 1,
                    "model_preconditioner": precond,
                },
            },
        )
    )
    problem = build_problem(cfg)
    freqs = list(cfg.continuation.bands[0].frequencies_hz)
    band = problem.make_band(freqs, problem.init_velocity)
    u_true = torch.stack([w.amplitude for w in band.true_wavefields]).detach()
    band.u_init = u_true.to(band.u_init.dtype)
    opt = build_optimiser(problem, band, n_iter)
    return opt, u_true, problem.truth_velocity.c[problem.grid.interior_slice].detach()


def schur_c(opt, u, c_int):
    """(S, H_cc) Gauss-Newton, in interior c, at (u, c): sum(R^2) = Phi."""
    a_p = opt.pde_weight * opt.pde_node_factor / (2 * u[0].numel() * opt.n_shots)
    a_d = opt.data_weight / (2 * opt._obs_traces.numel())  # noqa: SLF001
    S = torch.zeros(c_int.numel(), c_int.numel(), dtype=opt.dtype)
    H = torch.zeros_like(S)
    for s in range(opt.n_shots):

        def R(ur, ui, cc):
            uu = u.clone()
            uu[s] = torch.complex(ur, ui)
            c_full = opt.vm_in.build_full_c(cc)
            rp = opt.wave_eq.residual(uu, c_full, opt.sources)
            rd = opt.geometry.extract_observations(uu) - opt._obs_traces  # noqa: SLF001
            rp = (rp / opt.pde_scale)[s] * a_p**0.5
            rd = (rd / opt.data_scale)[s] * a_d**0.5
            return torch.cat(
                [
                    rp.real.flatten(),
                    rp.imag.flatten(),
                    rd.real.flatten(),
                    rd.imag.flatten(),
                ]
            )

        Jr, Ji, Jc = torch.autograd.functional.jacobian(
            R, (u[s].real.clone(), u[s].imag.clone(), c_int.clone()), vectorize=True
        )
        M = Jr.shape[0]
        Ju = torch.cat([Jr.reshape(M, -1), Ji.reshape(M, -1)], dim=1)
        Jc = Jc.reshape(M, -1)
        Q, _ = torch.linalg.qr(Ju)
        P = Jc - Q @ (Q.T @ Jc)
        S += P.T @ P
        H += Jc.T @ Jc
    return S, H


def split(S, H, dc):
    """Fractions of ||dc||^2 on eigenvectors of S (c metric) above relative
    thresholds, and of ||D^1/2 dc||^2 on eigenvectors of mu = D^-1/2 S D^-1/2
    (D = diag H, the H_zz metric pde_diagonal uses)."""
    ev, V = torch.linalg.eigh(S)
    ev = ev.clamp_min(0)
    coef = (V.T @ dc) ** 2
    tot = float(coef.sum())
    d = H.diagonal()
    Dh = d.sqrt()
    mu, W = torch.linalg.eigh(S / Dh[:, None] / Dh[None, :])
    mu = mu.clamp_min(0)
    w = (W.T @ (Dh * dc)) ** 2
    out = dict(
        n=int(ev.numel()),
        quad_dcSdc=float(dc @ S @ dc),
        mu_max=float(mu.max()),
        n_mu_gt_1e_2=int((mu > 1e-2).sum()),
        n_mu_gt_1e_4=int((mu > 1e-4).sum()),
    )
    for t in THRESHOLDS:
        keep = ev > t * ev.max()
        out[f"c_frac_rel_eig_gt_{t:g}"] = float(coef[keep].sum()) / tot
        out[f"rank_rel_{t:g}"] = int(keep.sum())
        km = mu > t
        out[f"hzz_frac_mu_gt_{t:g}"] = float(w[km].sum() / w.sum())
    # Cumulative over the top-k S eigenvectors, k = 10, 20, 30, 40, 63.
    order = torch.argsort(ev, descending=True)
    cum = torch.cumsum(coef[order], 0) / tot
    for k in (10, 20, 30, 40, 63, 100):
        out[f"c_frac_top{k}"] = float(cum[k - 1])
    return out


def main(seam="unit", max_iter=1000):
    checkpoints = [c for c in (50, 200, 1000, 3000) if c <= max_iter]
    setup = unit_setup if seam == "unit" else e2e_setup
    for precond in ("none", "pde_diagonal"):
        opt, u_true, c_true = setup(precond, max(checkpoints))
        sl = opt.grid.interior_slice
        u_true = u_true.to(opt.cdtype)
        snaps = {}

        def on_log(it):
            if it.iter == 0 or it.iter in checkpoints:
                snaps[it.iter] = (
                    it.c_full[sl].clone(),
                    it.u.clone(),
                    it.loss,
                    it.pde_term,
                    it.data_term,
                    it.n_evaluations,
                )

        t0 = time.perf_counter()
        opt.minimise(on_log=on_log)
        wall = time.perf_counter() - t0
        St, Ht = schur_c(opt, u_true, c_true)
        for k, (c, u, loss, pde, data, nev) in sorted(snaps.items()):
            dc = (c - c_true).flatten()
            row = dict(
                seam=seam,
                precond=precond,
                iter=k,
                n_eval=nev,
                wall_s=round(wall, 1),
                c_err=rel(c, c_true),
                u_err=rel(u[(...,) + sl], u_true[(...,) + sl]),
                loss=loss,
                pde_term=pde,
                data_term=data,
            )
            Si, Hi = schur_c(opt, u, c)
            row["at_iterate"] = split(Si, Hi, dc)
            row["at_truth"] = split(St, Ht, dc)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "unit", int(args[1]) if len(args) > 1 else 1000)
