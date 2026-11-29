"""Scratch for #131: joint-spectrum measurement, shared pieces (JBP §8).

Gauss-Newton blocks of the joint objective in closed form (JBP §2), on one
frequency, in the coordinates the solver sees: ``u_tilde = u / u_ref`` per
shot and the latent ``z_m``. With ``a = w_p / (2 N_int n_s n_f)``,
``alpha^2 = a / |lambda_tt|^2``, ``beta_s^2 = w_d u_ref_s^2 / (2 n_s n_f n_r
d_s^2)``, ``tau_s = beta_s^2 / alpha^2``, the real Hessian is ``2 J^T J`` with

    J_u,s = [alpha A ; beta_s P_s],   J_z,s = [alpha G_s ; 0],
    G_s   = -diag(lap u_tilde_s) E diag(dk/dz)        (E: PML replication)

so (Woodbury)

    H_zz = 2 alpha^2 sum_s Re diag(G_s^H G_s)
    S    = 2 alpha^2 sum_s Re (P_s A^-1 G_s)^H K_s (P_s A^-1 G_s),
    K_s  = (tau_s^-1 I + Y_s)^-1,   Y_s = P_s A^-1 A^-H P_s^T.

Wavefield block of shot s under ``B = |lambda_tt| C^-1`` (``C = A(c0)`` for
``initial_model``, ``A(c0) + i beta |lambda_tt|`` shifted), per ``2a``:

    H_v / 2a = C^-H (A^H A + tau_s P_s^T P_s) C^-1,

which at ``c = c0``, ``C = A`` is ``I + tau_s Z^H Z``, ``Z = P_s A^-1``.

``lambda~_s = 1 / (tau_s lambda_max(Y_s))`` at ``c0`` (vLH16's scale, JBP §2,
penalty-weight.md §3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from odil_wave import HelmholtzSolver


def np_(x):
    return x.detach().cpu().numpy()


@dataclass
class Setting:
    """One single-frequency problem, with the solver's fixed scales from its
    warm start at ``c0`` (``opt`` built on the band)."""

    opt: object  # JointFreqODIL at the warm start
    lam: float  # |lambda_tt|
    a: float
    alpha2: float
    tau: np.ndarray  # (n_s,)
    rho: np.ndarray  # u_ref per shot
    tr_flat: np.ndarray  # (n_tr,) flat node index of each transducer
    rec: np.ndarray  # (n_s, n_r) transducer index of each receiver
    E: sp.csr_matrix  # (N, n_z) PML replication
    L: sp.csr_matrix  # stretched Laplacian (k's coefficient, sign -)
    shape: tuple

    @classmethod
    def of(cls, opt):
        g = opt.grid
        geom = opt.geometry
        assert opt.nf == 1, "one frequency per Setting"
        _, lam_tt = opt.band.wavefield.frequency_selection.symbols_broadcast()
        lam = float(lam_tt.abs().flatten()[0])
        n_s = opt.n_shots
        n_r = geom.n_transducers - 1
        a = opt.pde_weight / (2 * opt.n_int * n_s * opt.nf)
        b = opt.data_weight / (2 * n_s * opt.nf * n_r)
        rho = np_(opt.u_ref).reshape(n_s)
        ds = np_(opt.data_scale).reshape(n_s)
        alpha2 = a / lam**2
        tau = b * rho**2 / ds**2 / alpha2
        tij = np_(geom.transducer_ij)
        tr_flat = tij[:, 0] * g.ny + tij[:, 1]
        rec = np_(geom.receivers)
        nzx, nzy = g.interior_nx, g.interior_ny
        idx = torch.arange(nzx * nzy, dtype=torch.float64).reshape(nzx, nzy)
        full = np_(opt.vm_in.build_full_c(idx.to(opt.dtype))).round().astype(np.int64)
        N = g.nx * g.ny
        E = sp.csr_matrix(
            (np.ones(N), (np.arange(N), full.reshape(-1))), shape=(N, nzx * nzy)
        )
        solver = HelmholtzSolver(
            opt.band.wavefield,
            geom,
            space_order=opt.wave_eq.space_order,
            damping_scale=opt.wave_eq.damping_scale,
        )
        cls_solver = solver
        A1 = solver.assemble_H_sparse(torch.full((g.nx, g.ny), float(g.c0)), 0)
        L = (lam_tt.flatten()[0].item() * sp.identity(N) - A1).tocsr()
        out = cls(opt, lam, a, alpha2, tau, rho, tr_flat, rec, E, L, (g.nx, g.ny))
        out.solver = cls_solver
        return out

    # -- operators -------------------------------------------------------- #
    def A(self, c_full: torch.Tensor) -> sp.csc_matrix:
        return self.solver.assemble_H_sparse(c_full, 0).astype(np.complex128).tocsc()

    def kappa(self, z: torch.Tensor) -> np.ndarray:
        """dk/dz per interior cell, k = (c/c0)^2 = 1/(c0^2 m)."""
        lat = self.opt.latent
        m = lat.m_of_z(z)
        return np_(-lat.dm_dz(z) / (self.opt.c0**2 * m.square())).reshape(-1)

    def u_tilde(self, u: torch.Tensor) -> np.ndarray:
        """(n_s, N) complex: u / u_ref, frequency 0."""
        n_s = self.opt.n_shots
        return np_(u[:, 0]).reshape(n_s, -1).astype(np.complex128) / self.rho[:, None]

    def W(self, lu) -> np.ndarray:
        """(n_tr, N): rows of A^-1 at the transducers (adjoint solves)."""
        N = self.E.shape[0]
        R = np.zeros((N, len(self.tr_flat)), dtype=np.complex128)
        R[self.tr_flat, np.arange(len(self.tr_flat))] = 1.0
        return lu.solve(R, trans="H").conj().T

    # -- model block ------------------------------------------------------ #
    def schur(self, ut: np.ndarray, c_full: torch.Tensor, z: torch.Tensor, lu=None):
        """(S, H_zz, W, lu) at (u_tilde, c), Gauss-Newton, 2 J^T J."""
        if lu is None:
            lu = spla.splu(self.A(c_full))
        W = self.W(lu)
        Yall = W @ W.conj().T
        kap = self.kappa(z)
        n_s = ut.shape[0]
        nz = self.E.shape[1]
        Hzz = np.zeros(nz)
        blocks = []
        for s in range(n_s):
            lapu = self.L @ ut[s]
            r = self.rec[s]
            Gw = (W[r] * lapu[None, :]) @ self.E  # (n_r, n_z), sign irrelevant
            Gw = Gw * kap[None, :]
            Hzz += np.asarray(self.E.T @ np.abs(lapu) ** 2).ravel() * kap**2
            Y = Yall[np.ix_(r, r)]
            K = np.linalg.inv(np.eye(len(r)) / self.tau[s] + Y)
            K = 0.5 * (K + K.conj().T)
            C = np.linalg.cholesky(K)  # K = C C^H
            Gam = C.conj().T @ Gw
            blocks.append(Gam.real)
            blocks.append(Gam.imag)
        Xi = np.concatenate(blocks, axis=0)
        S = 2 * self.alpha2 * (Xi.T @ Xi)
        Hzz = 2 * self.alpha2 * Hzz
        return S, Hzz, W, lu

    def lam_tilde(self, W: np.ndarray) -> np.ndarray:
        """Per shot lambda~ = 1 / (tau_s lambda_max(Y_s)) (W at c0)."""
        Yall = W @ W.conj().T
        out = []
        for s in range(len(self.tau)):
            r = self.rec[s]
            ymax = np.linalg.eigvalsh(Yall[np.ix_(r, r)])[-1]
            out.append(1.0 / (self.tau[s] * ymax))
        return np.array(out)

    def data_outliers(self, W: np.ndarray) -> list:
        """Per shot sorted 1 + tau_s eig(Y_s): the wavefield block's data
        outliers in v at c0 under A(c0)^-1."""
        Yall = W @ W.conj().T
        return [
            1.0 + self.tau[s] * np.linalg.eigvalsh(Yall[np.ix_(r, r)])
            for s, r in enumerate(self.rec)
        ]


# --------------------------------------------------------------------------- #
# Spectra summaries
# --------------------------------------------------------------------------- #
def mu_spectrum(S: np.ndarray, d: np.ndarray) -> np.ndarray:
    Dm = 1.0 / np.sqrt(d)
    return np.clip(sla.eigvalsh(Dm[:, None] * S * Dm[None, :]), 0, None)


def summarise_mu(mu: np.ndarray, rel_null: float = 1e-10) -> dict:
    mu = np.sort(mu)
    mx = float(mu[-1])
    nz = mu[mu > rel_null * mx]
    out = dict(
        n=int(mu.size),
        mu_max=mx,
        mu_median=float(np.median(mu)),
        q99=float(np.quantile(mu, 0.99)),
        q90=float(np.quantile(mu, 0.90)),
        n_gt_0p5=int((mu > 0.5).sum()),
        n_gt_1e_1=int((mu > 1e-1).sum()),
        n_gt_1e_2=int((mu > 1e-2).sum()),
        n_gt_1e_4=int((mu > 1e-4).sum()),
        n_gt_1e_6=int((mu > 1e-6).sum()),
        rank_rel_1e_10=int(nz.size),
        null_dim=int(mu.size - nz.size),
        mu_min_nonzero=float(nz[0]),
        kappa_plus_mu=float(mx / nz[0]),
    )
    # Exact block-diagonal scaling: {1} u {1 +- sqrt(1 - mu)}.
    m0 = float(nz[0])
    out["kappa_plus_exact_block"] = float(
        (1 + math.sqrt(max(0.0, 1 - m0))) / (1 - math.sqrt(max(0.0, 1 - m0)))
    )
    for t in (1e-2, 1e-4):
        sel = mu[mu > t]
        if sel.size:
            ms = float(sel[0])
            out[f"kappa_exact_block_mu_gt_{t:g}"] = float(
                (1 + math.sqrt(1 - ms)) / (1 - math.sqrt(1 - ms))
            )
    return out


def summarise_eigs(ev: np.ndarray, rel_null: float = 1e-11) -> dict:
    """kappa+, cluster count and outliers outside [0.5, 2] x median, of a
    (preconditioned) spectrum."""
    ev = np.sort(ev)
    mx = float(ev[-1])
    n_neg = int((ev < -rel_null * mx).sum())
    pos = ev[ev > rel_null * mx]
    med = float(np.median(pos))
    x = pos / med
    lg = np.log10(x)
    # 0.1-decade bins needed to hold 99% of the nonzero eigenvalues: the
    # fewest bins, greedily the fullest first.
    bins = np.floor(lg / 0.1).astype(int)
    _, counts = np.unique(bins, return_counts=True)
    cs = np.cumsum(np.sort(counts)[::-1])
    n_bins99 = int(np.searchsorted(cs, 0.99 * pos.size) + 1)
    # Clusters by largest-gap splitting: gaps over 0.5 decade.
    n_clusters = int((np.diff(lg) > 0.5).sum() + 1)
    return dict(
        n=int(ev.size),
        n_null=int(ev.size - pos.size - n_neg),
        n_negative=n_neg,
        lam_min_pos=float(pos[0]),
        lam_max=mx,
        median=med,
        kappa_plus=float(mx / pos[0]),
        n_bins99_0p1dec=n_bins99,
        n_clusters_gap0p5dec=n_clusters,
        n_out_lo=int((x < 0.5).sum()),
        n_out_hi=int((x > 2).sum()),
    )


# --------------------------------------------------------------------------- #
# Wavefield block of one shot, matrix-free (tier 1)
# --------------------------------------------------------------------------- #
class WavefieldBlock:
    """``H = X^H X + tau P^T P``-type block in ``v``, normalised to 1 at
    ``c0``: ``Hn = C^-H (A^H A + tau P^T P) C^-1 * |lam|^2 / |lam|^2``.

    With ``C`` the preconditioner's matrix (``A(c0)`` or shifted) and ``A``
    the state's operator: ``Hn = (A C^-1)^H (A C^-1) + tau (P C^-1)^H (P
    C^-1)`` scaled by ``|lam|^2 / |lam|^2 = 1`` once ``C`` carries the
    ``|lam|`` (``B = |lam| C^-1``, ``H_v = 2 alpha^2 B^H(...)B = 2a Hn``).
    """

    def __init__(self, A, C, lu_A, lu_C, p_idx, tau, W_state=None):
        self.A, self.C = A, C
        self.luA, self.luC = lu_A, lu_C
        self.p = np.asarray(p_idx)
        self.tau = float(tau)
        self.N = A.shape[0]
        self.AH = A.conj().T.tocsc()
        self.CH = C.conj().T.tocsc()
        if W_state is not None and tau > 0:
            Y = W_state @ W_state.conj().T
            self.K = np.linalg.inv(np.eye(len(self.p)) / self.tau + Y)
        else:
            self.K = None

    def P(self, x):
        return x[self.p]

    def PT(self, y):
        out = np.zeros(self.N, dtype=np.complex128)
        out[self.p] = y
        return out

    def matvec(self, x):
        y = self.luC.solve(x)
        out = self.AH @ (self.A @ y)
        if self.tau > 0:
            out = out + self.tau * self.PT(self.P(y))
        return self.luC.solve(out, trans="H")

    def inv_matvec(self, x):
        """Hn^-1 x = C (A^H A + tau P^T P)^-1 C^H x (Woodbury)."""
        g = self.CH @ x
        t = self.luA.solve(self.luA.solve(g, trans="H"))
        if self.K is not None:
            q = self.PT(self.K @ self.P(t))
            t = t - self.luA.solve(self.luA.solve(q, trans="H"))
        return self.C @ t

    def extremes(self, k=6, tol=1e-6):
        N = self.N
        op = spla.LinearOperator((N, N), matvec=self.matvec, dtype=np.complex128)
        top = spla.eigsh(op, k=k, which="LA", tol=tol, return_eigenvectors=False)
        iop = spla.LinearOperator((N, N), matvec=self.inv_matvec, dtype=np.complex128)
        bot = spla.eigsh(iop, k=k, which="LA", tol=tol, return_eigenvectors=False)
        return np.sort(top.real), np.sort(1.0 / bot.real)

    def dense(self):
        """Full spectrum (small N only)."""
        Ci = self.luC.solve(np.eye(self.N, dtype=np.complex128))
        X = self.A @ Ci
        H = X.conj().T @ X
        if self.tau > 0:
            Z = Ci[self.p]
            H = H + self.tau * (Z.conj().T @ Z)
        return sla.eigvalsh(0.5 * (H + H.conj().T), driver="evd")
