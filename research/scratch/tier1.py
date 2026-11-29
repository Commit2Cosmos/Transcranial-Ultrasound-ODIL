"""Scratch for #131, tier 1 (JBP §8): block-dense spectra by the closed form.

    uv run python research/scratch/tier1.py family N_INT PML [N_TR]
    uv run python research/scratch/tier1.py coarse
    uv run python research/scratch/tier1.py lamtilde H_MM

family: #96's physical problem (0.05 m, tier0.problem) refined, 40 kHz,
        overdensity and ring truths; states (a) c0 warm start, (b) truth with
        the true wavefield A(c*)^-1 q.
coarse: the current default config at 4 mm (63^2 interior, PML 8, 76
        transducers, order 4, 80 kHz); states (a), (b), (c) record 0002's final
        model subsampled [::2, ::2], with u = A(c)^-1 q, and (b0002) 0002's own
        truth, the reference for (c)'s error split. Record 0002 is read from
        REC0002 (default: outputs/experiments/0002-.../runs/01_initial-model).
lamtilde: lambda~_0 per shot on the current default at H_MM (2 or 1) mm, at
        40, 80 and 160 kHz.

Per state: mu spectrum (Schur S against diag H_zz), rank / null / kappa+,
H_zz quantiles, corr(log H_zz, log diag S), the shear + diag(S) model-block
spectrum (fresh and with diag S from c0), data outliers 1 + tau eig(Y),
moved cells, and the wavefield block of shot 0 under each M (built at c0):
extremes by Lanczos, or the full spectrum if N <= DENSE_MAX.

Prints JSON lines.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import jsm  # noqa: E402
import tier0  # noqa: E402

from odil_wave.experiment import resolve_config  # noqa: E402
from odil_wave.experiment.problem import build_problem  # noqa: E402
from odil_wave.experiment.runner import build_optimiser  # noqa: E402

torch.set_default_dtype(torch.float64)
DENSE_MAX = 6400
REC0002 = Path(
    os.environ.get(
        "REC0002",
        Path(__file__).resolve().parents[2]
        / "outputs/experiments/0002-wavefield-preconditioner/runs/01_initial-model",
    )
)
SHIFTS = {"bd_now": 0.0, "shift+0.1": 0.1, "shift-0.1": -0.1, "shift+0.2": 0.2}


def emit(row):
    print(json.dumps(row), flush=True)


def solve_u(opt, st, c_full):
    """u = A(c)^-1 q per shot, frequency 0, as (n_s, 1, nx, ny)."""
    zero = torch.zeros_like(opt.u_seed)
    rhs = -opt.wave_eq.residual(zero, c_full, opt.sources)  # A u - q at u = 0
    lu = spla.splu(st.A(c_full))
    n_s = opt.n_shots
    b = jsm.np_(rhs[:, 0]).reshape(n_s, -1).T.astype(np.complex128)
    u = lu.solve(b).T.reshape(n_s, 1, *st.shape)
    return torch.from_numpy(u).to(opt.cdtype)


def quant(x):
    q = np.quantile(x, [0, 0.01, 0.5, 0.99, 1])
    return dict(
        min=q[0], q01=q[1], med=q[2], q99=q[3], max=q[4], max_over_min=q[4] / q[0]
    )


def dense_block(A, C, p, tau, wood=False):
    N = A.shape[0]
    Ci = np.linalg.inv(C.toarray())
    X = A @ Ci
    H = X.conj().T @ X
    del X
    Z = Ci[p]
    del Ci
    H += tau * (Z.conj().T @ Z)
    if wood:
        _, sv, Vh = np.linalg.svd(Z, full_matrices=False)
        fac = (1 + tau * sv**2) ** -0.5 - 1
        F = np.eye(N) + (Vh.conj().T * fac) @ Vh
        H = F.conj().T @ H @ F
    return sla.eigvalsh(0.5 * (H + H.conj().T), driver="evd")


def split(S, Hzz, dz):
    evS, VS = sla.eigh(S, driver="evd")
    cz = (VS.T @ dz) ** 2
    Dh = np.sqrt(Hzz)
    mu, Wm = sla.eigh(S / Dh[:, None] / Dh[None, :], driver="evd")
    cw = (Wm.T @ (Dh * dz)) ** 2
    out = {
        f"z_eig_rel_gt_{t:g}": float(cz[evS > t * evS.max()].sum() / cz.sum())
        for t in (1e-2, 1e-4, 1e-6, 1e-10)
    }
    out |= {
        f"Hzz_mu_gt_{t:g}": float(cw[mu > t].sum() / cw.sum())
        for t in (1e-2, 1e-4, 1e-6)
    }
    return out


class Analysis:
    def __init__(self, opt, label):
        self.opt = opt
        self.label = label
        self.st = jsm.Setting.of(opt)
        self.z0 = opt.init_params()[2]
        self.c0_full = opt.c_full_of_z(self.z0)
        self.A0 = self.st.A(self.c0_full)
        self.lu0 = spla.splu(self.A0)
        self.p0 = self.st.tr_flat[self.st.rec[0]]
        self.Cs = {}
        self.diagS0 = None
        lam = self.st.lam
        N = self.A0.shape[0]
        for name, sh in SHIFTS.items():
            C = (self.A0 + 1j * sh * lam * _eye(N)).tocsc()
            self.Cs[name] = (C, self.lu0 if sh == 0 else spla.splu(C))

    def state(self, name, ut, z, z_ref=None, note=None):
        t0 = time.perf_counter()
        st, opt = self.st, self.opt
        c_full = opt.c_full_of_z(z)
        S, Hzz, W, lu = st.schur(ut, c_full, z)
        if self.diagS0 is None:
            self.diagS0 = np.diag(S).copy()
        mu = jsm.mu_spectrum(S, Hzz)
        dS = np.clip(np.diag(S), 1e-300, None)
        row = dict(
            problem=self.label,
            state=name,
            note=note,
            N=int(self.A0.shape[0]),
            n_z=int(S.shape[0]),
            n_shots=int(opt.n_shots),
            mu=jsm.summarise_mu(mu),
            Hzz=quant(Hzz),
            corr_logHzz_logdiagS=float(np.corrcoef(np.log(Hzz), np.log(dS))[0, 1]),
        )
        for tag, d in (("fresh", dS), ("diagS_c0", np.clip(self.diagS0, 1e-300, None))):
            ev = np.clip(
                sla.eigvalsh(
                    S / np.sqrt(d)[:, None] / np.sqrt(d)[None, :], driver="evd"
                ),
                0,
                None,
            )
            row[f"shear_diagS_{tag}"] = jsm.summarise_eigs(ev, rel_null=1e-10)
        outl = st.data_outliers(W)
        mx = np.array([o.max() for o in outl])
        cnt = np.array([(o > 2).sum() for o in outl])
        row["data_outliers_fresh"] = dict(
            n_per_shot=len(outl[0]),
            max_min=float(mx.min()),
            max_med=float(np.median(mx)),
            max_max=float(mx.max()),
            min_all=float(min(o.min() for o in outl)),
            n_gt2_med=float(np.median(cnt)),
        )
        lt = st.lam_tilde(W)
        row["lam_tilde"] = dict(
            min=float(lt.min()), med=float(np.median(lt)), max=float(lt.max())
        )
        row["tau"] = dict(min=float(st.tau.min()), max=float(st.tau.max()))
        k = (c_full / opt.c0) ** 2
        k0 = (self.c0_full / opt.c0) ** 2
        row["moved_full_nodes"] = int((~torch.isclose(k, k0, rtol=1e-12, atol=0)).sum())
        dA = (st.A(c_full) - self.A0).tocsr()
        dA.eliminate_zeros()
        row["rank_A_minus_A0_rows"] = int((np.diff(dA.indptr) > 0).sum())
        # Wavefield block, shot 0, under each M built at c0.
        A = st.A(c_full)
        N = A.shape[0]
        wb = {}
        for mname, (C, luC) in self.Cs.items():
            if N <= DENSE_MAX:
                ev = dense_block(A, C, self.p0, st.tau[0])
                e = jsm.summarise_eigs(ev)
                e["n_gt_2"] = int((ev > 2).sum())
                e["n_lt_0p5"] = int((ev < 0.5).sum())
            else:
                blk = jsm.WavefieldBlock(
                    A, C, lu, luC, self.p0, st.tau[0], W_state=W[st.rec[0]]
                )
                top, bot = blk.extremes(k=4)
                e = dict(
                    top=top.tolist(), bottom=bot.tolist(), kappa=float(top[-1] / bot[0])
                )
            wb[mname] = e
        if N <= DENSE_MAX:
            ev = dense_block(A, self.Cs["bd_now"][0], self.p0, st.tau[0], wood=True)
            wb["wood"] = jsm.summarise_eigs(ev) | dict(
                n_gt_2=int((ev > 2).sum()), n_lt_0p5=int((ev < 0.5).sum())
            )
        row["wavefield_shot0"] = wb
        if z_ref is not None:
            dz = (z - z_ref).flatten().numpy()
            row["dz_split_at_state"] = split(S, Hzz, dz)
            row["z_err_rel"] = float(np.linalg.norm(dz) / np.linalg.norm(z_ref.numpy()))
        row["wall_s"] = round(time.perf_counter() - t0, 1)
        emit(row)
        return S, Hzz


def _eye(N):
    import scipy.sparse as sp

    return sp.identity(N, dtype=np.complex128, format="csc")


def family(n_int, pml, n_tr=8):
    for truth in ("overdensity", "ring"):
        opt, _, c_true, g = tier0.problem(n_int=n_int, pml=pml, n_tr=n_tr, truth=truth)
        an = Analysis(opt, f"family_{n_int}+{pml}_{truth}_ntr{n_tr}")
        st = an.st
        an.state("a_c0", st.u_tilde(opt.u_seed), an.z0)
        z_true = opt.latent.z_of_c(c_true[g.interior_slice])
        u = solve_u(opt, st, opt.c_full_of_z(z_true))
        an.state("b_truth", st.u_tilde(u), z_true)


def default_cfg(extra):
    base = {"runtime": {"dtype": "float64"}}
    return resolve_config(_merge(base, extra))


def _merge(a, b):
    from odil_wave.experiment import deep_merge

    return deep_merge(a, b)


def coarse():
    cfg = default_cfg({"grid": {"interior_shape": [63, 63]}, "pml": {"width": 8}})
    pr = build_problem(cfg)
    band = pr.make_band([80e3], pr.init_velocity)
    opt = build_optimiser(pr, band, 1)
    an = Analysis(opt, "coarse_default_4mm")
    st, sl = an.st, pr.grid.interior_slice
    an.state("a_c0", st.u_tilde(opt.u_seed), an.z0)
    z_true = opt.latent.z_of_c(pr.truth_velocity.c[sl])
    u = solve_u(opt, st, opt.c_full_of_z(z_true))
    an.state("b_truth", st.u_tilde(u), z_true)
    arr = np.load(REC0002 / "bands/band_00_80khz/arrays.npz")
    prob = np.load(REC0002 / "problem.npz")
    c_fin = torch.from_numpy(arr["c"][::2, ::2].astype(np.float64))
    c_star = torch.from_numpy(prob["c_star"][::2, ::2].astype(np.float64))
    z_star = opt.latent.z_of_c(c_star)
    u = solve_u(opt, st, opt.c_full_of_z(z_star))
    an.state(
        "b0002_truth",
        st.u_tilde(u),
        z_star,
        note="record 0002's truth (old default), subsampled",
    )
    z_fin = opt.latent.z_of_c(c_fin)
    u = solve_u(opt, st, opt.c_full_of_z(z_fin))
    an.state(
        "c_0002_final",
        st.u_tilde(u),
        z_fin,
        z_ref=z_star,
        note="0002 final c [::2,::2], u = A(c)^-1 q; error vs 0002 truth",
    )


def lamtilde(h_mm):
    n_int, pml = {2: (125, 15), 1: (249, 30)}[int(h_mm)]
    cfg = default_cfg(
        {"grid": {"interior_shape": [n_int, n_int]}, "pml": {"width": pml}}
    )
    pr = build_problem(cfg)
    for f in (40e3, 80e3, 160e3):
        t0 = time.perf_counter()
        band = pr.make_band([f], pr.init_velocity)
        opt = build_optimiser(pr, band, 1)
        st = jsm.Setting.of(opt)
        z0 = opt.init_params()[2]
        lu = spla.splu(st.A(opt.c_full_of_z(z0)))
        W = st.W(lu)
        lt = st.lam_tilde(W)
        outl = st.data_outliers(W)
        mx = np.array([o.max() for o in outl])
        mn = np.array([o.min() for o in outl])
        emit(
            dict(
                problem=f"default_{h_mm}mm",
                f_hz=f,
                N=int(st.E.shape[0]),
                n_shots=int(opt.n_shots),
                n_r=int(st.rec.shape[1]),
                lam_tilde=quant(lt),
                tau=quant(st.tau),
                data_outlier_max=quant(mx),
                data_outlier_min=quant(mn),
                wall_s=round(time.perf_counter() - t0, 1),
            )
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "family":
        family(*(int(x) for x in sys.argv[2:]))
    elif mode == "coarse":
        coarse()
    else:
        lamtilde(float(sys.argv[2]))
