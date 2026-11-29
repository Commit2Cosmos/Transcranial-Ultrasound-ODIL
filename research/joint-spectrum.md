# Joint-spectrum measurement: tiers 0 and 1 (#131)

Question (#131): which preconditioner candidate of [joint-block-preconditioning.md](joint-block-preconditioning.md) (**JBP**) §1 to build next, decided by JBP §8's measurement, tiers 0 and 1 only. Also: #98's `range(S)`/`null(S)` split of the case-3 plateau error, with and without `pde_diagonal` (#113 depends on it), and λ̃₀ on the current default per frequency and at two resolutions (#132's open question 1, which #86 and #80 depend on).

Scope: JBP §2, §5, §7, §8; [penalty-weight.md](penalty-weight.md) (**PW**) §3, §6; [data-weight-sweep.md](data-weight-sweep.md); `odil_wave/optimisation/joint_odil.py`, `odil_wave/optimisation/preconditioners.py`. No production code changed.

Domain terms follow `GLOSSARY.md`: **Wavefield block**, **Model block**, **Initial model**, **Warm start**, **True model**, **Inverse crime**, **Transducer**, **PDE term**, **Data term**, **Scratch run**.

Provenance tags:

- **[P]**: measured in a scratch run in this session (scripts in `research/scratch/`, JSON lines in `research/scratch/results/`). It indicates, it doesn't establish. Under the glossary's rule for scratch runs, no experiment record may cite it.
- **[R]**: read from this repo's code, issues or research notes.
- **[I]**: my own inference.

Base: `fb4defb` (main; the operator is the same as at `74f8fbd`, the two merges since are research notes only).

## 1. Verdict

1. **#98's plateau error lies in `null(S)`, which no preconditioner can target** [P]. On the unit problem's case 3, at 1000 iterations, 81% of `‖c − c*‖²` lies in `null(S)` without a model preconditioner, and 99.0% with `pde_diagonal`. Almost none of it (0.1–0.3%) lies on modes with `μ > 1e-2`. `rank(S)` at the true model is 63 of 400 cells, set by the 8 transducers' data, at every threshold from 1e-6 to 1e-10. By JBP's decision table this goes to frequencies, acquisition or a regulariser (#141, #143), not to a preconditioner (§5).
2. **At the warm start, the data outliers set `λ_max` of the preconditioned wavefield block, and there are many** [P]. On the coarse default (4 mm, 76 transducers, 80 kHz), `A(c₀)⁻¹` leaves 75 outliers per shot, up to 2.6e3× the bulk. The data-term Woodbury factor (JBP candidate 2) removes them exactly (κ 2.6e3 → 1). At the true model it still gives κ 2.2e4 against 1.0e5. At record 0002's final model it gives 1.8e3 against 4.9e4 (§3). On the tier-0 joint Hessian it cuts κ⁺ 31–38× at `c₀` and at the mild truth, and 29–31× at #93's `none` iterates (§4).
3. **Outliers beyond the data's track the moved cells; the shift doesn't remove them** [P]. On the 39² ring, 148 moved nodes give 148 outliers above 2 under Woodbury, and 155 under `A(c₀)⁻¹` (7 data, 148 moved). Shifting by `β = ±0.1, 0.2` leaves the count about the same (`−0.1` raises it): it trades `λ_max` against `λ_min`. At `c₀` it costs a factor 3–4 in κ, and `β = −0.1` is near-resonant on the coarse default (κ 2e7).
4. **Shear plus `diag(S)` doesn't lift the model block on the coarse default** [P]. `κ⁺` of `diag(S)^−½ S diag(S)^−½` is 9.7e9, the same as `μ`'s 9.9e9. `H_zz` is a poor proxy for `diag(S)` there: `corr(log H_zz, log diag S)` = 0.09 at `c₀`, 0.69 at the truth. On the 28²–77² family the shear gains about 10× over the exact block-diagonal bound (9e4 against 9e5) and holds at the truth (stale `diag S`). On tier 0 it reaches κ⁺ ≈ 230 while fresh (Woodbury: 2.8e3), but only 1.7× better than Woodbury at a 3000 m/s ring. It can't touch #98's error, which lies in `null(S)` (result 1).
5. **λ̃₀ on the current default: 2.2e-3, 4.0e-4 and 5.1e-5 at 40, 80 and 160 kHz (2 mm); within 1–20% at 1 mm** [P]. λ̃₀ falls about `f^−2.5` to `f^−3`. At 80 kHz it is 1.9× JBP's 2.1e-4 on the old default. Across shots it varies by 1.14–1.33×. So a fixed `w_d/w_p` drifts by 44× across 40–160 kHz, well past PW's 3× threshold for option 3 (§6).

**Recommendation.** **Candidate 2, the data-term Woodbury factor, becomes a feature ticket, plus an experiment on #128.** It is exact at `c₀`, beats every other candidate there and at record 0002's final model, and nearly ties the best shift at the true model, without the shift's cost at `c₀`. Its gain grows with frequency, because λ̃₀ falls. Two caveats go into the ticket:

- **#80 can erase most of its value.** If #80 moves `w_d` to 1e-2–1e-3, as PW predicts, the 80 kHz outliers drop to about 25 and 3.5. The test should run at the `w_d` #80 picks, or across two values.
- **It doesn't address result 1 or staleness.** The skull's moved cells still give κ 1e4–2e4. Refresh (candidate 4) is the follow-on, not the shift.

**Drop**: the shift (1) and shear plus `diag(S)` (5) for now. **Model block**: no preconditioner for #98. Its `μ` spread is wide and full rank on the coarse default (rank 3500 of 3969, κ⁺ 1e10). A dense or probed `S` would only matter for the range part, and confirming it at 2 mm needs tier 2 (§7).

## 2. Method

Closed form, JBP §2, in the solver's own coordinates `ũ = u/u_ref` per shot and the latent `z`, one frequency. With `a = w_p/(2N_int n_s n_f)`, `α² = a/|λ_tt|²` and `τ_s = β_s²/α²`, the Gauss-Newton Hessian is `2JᵀJ` with `J_u = [αA; β_sP]`, `J_z = [αG_s; 0]`, `G_s = −diag(lap ũ_s)·E·diag(dk/dz)` (`E` the PML replication), and

```
S = 2α² Σ_s Re (P A⁻¹G_s)ᴴ K_s (P A⁻¹G_s),   K_s = (τ_s⁻¹I + Y_s)⁻¹,   Y_s = P A⁻¹A⁻ᴴPᵀ
μ = eig(H_zz^−½ S H_zz^−½),    exact block-diagonal spectrum {1} ∪ {1 ± √(1−μ)}
λ̃_s = 1/(τ_s λ_max(Y_s)) at c₀
wavefield block of shot s under B = |λ_tt| C⁻¹, per 2a:   C⁻ᴴ(AᴴA + τ_s PᵀP)C⁻¹
```

`C = A(c₀)` is `initial_model` (**bd_now**), `C = A(c₀) + iβ|λ_tt|` the shift, and `B(I + τZᴴZ)^−½` with `Z = PC⁻¹` the Woodbury factor (**wood**), all built at `c₀`. At `c₀`, `bd_now` gives `I + τZᴴZ`, bulk 1. `pde_diagonal` with `initial_model` targets the same `2a`, so the model block's diagonal sits at the wavefield bulk.

Check: the closed-form `S` matches the Schur complement of autograd's exact Hessian of the production objective to 1.7e-12 (relative), and `H_zz` to 1.8e-15 [P, tier 0 at `c₀`].

| Tier | Problem | Unknowns | What |
|---|---|---|---|
| 0, dense | #96's 28² (20² + PML 4, 0.05 m, 40 kHz), 4 transducers, float64; overdensity (+120 m/s, r 12 mm) and ring (3000 m/s, r 8–12 mm) | 6672 | autograd Hessian of the production objective (second-order terms where `r ≠ 0`), `M^THM` for each `M`, eigenvectors for the error split |
| 1, family | same physics at 39² + PML 8 and 77² + PML 16 (and 20² + PML 4), 8 transducers | 3025–11881 nodes per shot, 1521–5929 cells | closed-form `S`, `μ`, data outliers; wavefield block of shot 0: dense if N ≤ 6400, else Lanczos extremes |
| 1, coarse default | current default config at 4 mm: 63² + PML 8, order 4, 76 transducers, 80 kHz, Shepp-Logan, float64 | 6241 nodes per shot, 3969 cells, 76 shots | as above, dense wavefield block |

States: (a) warm start at `c₀`; (b) true model with `u = A(c*)⁻¹q`; (c) record 0002's final model subsampled `[::2, ::2]` onto the 4 mm grid, `u = A(c)⁻¹q`. Record 0002 ran the old default (order 2, PML 40, 64 transducers, a different Shepp-Logan), so (c)'s error is measured against 0002's own truth, also subsampled (state b0002). (d) is #93's case 2 and 3 iterates on tier 0.

Not as JBP §8 planned:

- The coarse default is the current one (76 transducers, PML 8, stretched-coordinate PML), not JBP's 62² + PML 20 with 16 transducers.
- `sigma_s` = 2.5 mm is under the 4 mm grid step, so the source is nearly a point there. The config's constraint checks weren't run on this scratch grid.
- "Coupling, singular values of `C`" is reported through `μ` (the singular values of `H_uu^−½H_uzH_zz^−½` are `√(1−μ)`, JBP §2) and `corr(log H_zz, log diag S)`.

## 3. Report (tier 1)

### Model block and coupling

| Problem / state | n_z | rank(S) | null | μ_max | #μ > 1e-2 | #μ > 1e-4 | κ⁺(μ) | κ⁺ exact block | κ⁺ shear + diag S (fresh / c₀) | H_zz max/min | corr(log H_zz, log diag S) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20² overdensity, a | 400 | 63 | 337 | 0.41 | 27 | 56 | 1.2e5 | 1.1e6 | 8.2e4 / 8.2e4 | 849 | 0.95 |
| 20² overdensity, b | 400 | 63 | 337 | 0.34 | 25 | 56 | 1.1e5 | 1.3e6 | 9.9e4 / 8.4e4 | 839 | 0.97 |
| 39² overdensity, a | 1521 | 63 | 1458 | 0.39 | 27 | 56 | 9.1e4 | 9.4e5 | 8.9e4 / 8.9e4 | 1.3e4 | 0.95 |
| 39² overdensity, b | 1521 | 63 | 1458 | 0.34 | 26 | 55 | 8.7e4 | 1.0e6 | 1.1e5 / 8.6e4 | 1.3e4 | 0.96 |
| 39² ring, b | 1521 | 63 | 1458 | 0.32 | 23 | 54 | 9.2e4 | 1.2e6 | 1.3e5 / 9.9e4 | 9.3e4 | 0.96 |
| 77² overdensity, a | 5929 | 63 | 5866 | 0.42 | 28 | 57 | 8.0e4 | 7.7e5 | 9.9e4 / 9.9e4 | 2.2e5 | 0.94 |
| 77² overdensity, b | 5929 | 63 | 5866 | 0.36 | 27 | 56 | 7.8e4 | 8.6e5 | 1.2e5 / 9.8e4 | 2.1e5 | 0.95 |
| 77² ring, b | 5929 | 63 | 5866 | 0.34 | 25 | 56 | 8.0e4 | 9.3e5 | 1.5e5 / 1.1e5 | 1.5e6 | 0.98 |
| coarse default, a | 3969 | 3519 | 450 | 0.63 | 1811 | 2418 | 9.9e9 | 6.3e10 | 9.7e9 / 9.7e9 | 19 | 0.09 |
| coarse default, b | 3969 | 3457 | 512 | 0.62 | 1285 | 2298 | 9.9e9 | 6.4e10 | 9.9e9 / 1.0e10 | 418 | 0.69 |
| coarse default, c (0002 final) | 3969 | 3490 | 479 | 0.62 | 1473 | 2359 | 9.8e9 | 6.3e10 | 9.9e9 / 9.9e9 | 56 | 0.23 |

Rank at relative 1e-10 of `μ_max`. "Exact block" is `(1+√(1−μ_min))/(1−√(1−μ_min))` over the nonzero `μ`, the best any block-diagonal `M` can do; restricted to `μ > 1e-2` it is 340–390 everywhere. "Shear + diag S" is the model block of an exact shear with `s = √(2a/diag S)`, `diag S` fresh or from `c₀` (stale). Ring at state a is within 6% of overdensity's (same `c₀`, different velocity bounds).

Reading [P, I]:

- **`rank(S)` is fixed by the data, not the grid.** 63 on every grid at 8 transducers. Refining from 20² to 77² grows `null(S)` from 337 to 5866 cells. At 76 transducers on the 4 mm grid the data (76·75 traces) outnumber the cells, and `S` is nearly full rank (null 450–512).
- **κ⁺ of the model block is set by the smallest `μ`, and nothing block-diagonal reaches it.** On the coarse default, μ runs over ten decades.
- **`H_zz` stands in for `diag(S)` only on small problems with few transducers.** At 76 transducers the correlation drops to 0.09 at `c₀`, so `pde_diagonal` scales the cells by a quantity unrelated to their reduced curvature there.

### Wavefield block of shot 0 (per 2a, `M` built at `c₀`)

| Problem / state | moved nodes | bd_now κ⁺ (n > 2) | wood κ⁺ (n > 2) | shift +0.1 | shift −0.1 | shift +0.2 | data outliers per shot, max (median shot) |
|---|---|---|---|---|---|---|---|
| 39² overdensity, a | 0 | 37 (7) | 1 (0) | 43 | 66 | 47 | 33 |
| 39² overdensity, b | 261 | 39 (7) | 1.7 (0) | 43 | 67 | 47 | 32 |
| 39² ring, a | 0 | 44 (7) | 1 (0) | 51 | 81 | 56 | 39 |
| 39² ring, b | 148 | 103 (155) | 40 (148) | 100 | 151 | 116 | 35 |
| 77² overdensity, a (Lanczos) | 0 | 35 | — | 40 | 62 | 44 | 32 |
| 77² ring, b (Lanczos) | 576 | 108 | — | 99 | 156 | 111 | 34 |
| coarse default, a | 0 | 2.6e3 (75) | 1 (0) | 8.1e3 | 2.0e7 | 1.1e4 | 2.9e3 |
| coarse default, b | 1457 | 1.0e5 (343) | 2.2e4 (268) | 2.3e4 | 1.2e8 | 1.7e4 | 2.9e3 |
| coarse default, b0002 | 1436 | 6.7e4 (232) | 1.4e4 (157) | 1.6e4 | 7.8e7 | 1.3e4 | 2.8e3 |
| coarse default, c | 6241 | 4.9e4 (315) | 1.8e3 (240) | 1.3e4 | 5.5e7 | 1.2e4 | 3.0e3 |

`n > 2`: eigenvalues above twice the bulk (dense only). Woodbury's Lanczos form wasn't built. Moved nodes count full-grid nodes whose `k` differs from `c₀`'s. The number of nonzero rows of `A(c) − A(c₀)`, which is `rank(A(c)A(c₀)⁻¹ − I)` here, equals it in every case.

Reading [P, I]:

- **At `c₀` the data outliers are the whole story**, and Woodbury makes the block the identity. Their size is `1 + 1/λ̃` at the top, so it grows as λ̃ falls with frequency (§6).
- **Moved cells add outliers one for one** (ring 39²: 148 moved, 148 above 2 under Woodbury). At the skull (coarse b) they also add 86 eigenvalues below 0.5, down to 0.026. Woodbury still removes the data part (1.0e5 → 2.2e4 at b, 4.9e4 → 1.8e3 at c).
- **The shift is no answer to staleness on this operator.** `+0.1`/`+0.2` cut κ at the skull 4–6× against `bd_now`, but cost 3–4× at `c₀`, and they keep every moved-cell outlier. `−0.1` is near-resonant. Woodbury beats `+0.2` at state c (1.8e3 against 1.2e4) and nearly ties at b (2.2e4 against 1.7e4). Shift plus Woodbury wasn't measured.
- JBP's old-default numbers (κ 1.16e5 at the truth under `A(c₀)⁻¹`, 1.9–2.2e4 shifted) carry over to the current default at 4 mm: 1.0e5 and 1.7–2.3e4.

## 4. Tier 0: joint spectra and where the error lies

28² (20² + PML 4), 4 transducers, 40 kHz, 6672 unknowns, exact (autograd) Hessian of the production objective, eigenvalues of `MᵀHM/2a` [P, `tier0.py 4`]. Every `M` is built at `c₀`. The shears are exact at `c₀` and stale elsewhere. d-states are #93's case 2 (true model, warm-start `u`) and case 3 (true `u`, homogeneous model) after 200 iterations, with `none` or `pde_diagonal`.

| Truth / state | moved | raw | bd_now | wood | shift +0.1 | shift −0.1 | shift +0.2 | shear, `H_zz` scale | shear, `diag S` scale | c err |
|---|---|---|---|---|---|---|---|---|---|---|
| overdensity, a | 0 | 5.9e6 | 9.4e4 | **2.8e3** | 6.5e4 | 1.4e5 | 4.6e4 | 4.7e4 | **224** | 3.25% |
| overdensity, b | 68 | 9.5e6 | 1.0e5 | **3.3e3** | 6.9e4 | 1.5e5 | 4.9e4 | 5.0e4 | **249** | 0 |
| ring, a | 0 | 1.1e6 | 1.1e5 | **2.8e3** | 7.3e4 | 1.6e5 | 5.2e4 | 5.3e4 | **223** | — |
| ring, b | 36 | 1.4e7 | 1.7e5 | 5.7e4 | 1.2e5 | 2.5e5 | 9.1e4 | 8.7e4 | **3.4e4** | 0 |
| d case 2, none | 784 | 4.7e10 | 1.6e8 | 5.2e6 | 1.1e8 | 2.4e8 | 7.8e7 | 8.0e7 | 1.2e6 | 0.10% |
| d case 2, pde_diagonal | 784 | 9.7e10 | 9.7e10 | 7.2e10 | 7.8e10 | 8.5e10 | 8.8e10 | 8.0e10 | 9.0e10 | 8.6% |
| d case 3, none | 784 | 7.5e10 | 1.4e8 | 4.8e6 | 9.4e7 | 2.1e8 | 6.7e7 | 6.7e7 | 1.2e6 | 1.7% |
| d case 3, pde_diagonal | 784 | 9.3e10 | 9.5e10 | 2.0e10 | 9.9e10 | 8.9e10 | 7.0e10 | 7.3e10 | 4.6e9 | 0.41% |

κ⁺ over the eigenvalues above 1e-11 of the largest. At a and b the Hessian is PSD with a 385-dimensional null space (the model block's `null(S)`; `rank(S)` = 15 at 4 transducers). At the d-states `r ≠ 0`, and the exact Hessian has 150–230 negative or numerically zero eigenvalues, so κ⁺ there is a loose guide only. Woodbury inside the shear (`shear_diagS_wood`) gives the same κ⁺ as `shear_diagS`, and only cuts the outlier count above 2 (36 → 12 at a).

Where the error lies, as shares of `‖M⁻¹(x − x*)‖²` over the eigenvalues of `MᵀHM/2a`:

| d-state | M | null | ≤ 1e-4 | (1e-4, 1e-2] | (1e-2, 0.5] | [0.5, 2] bulk | > 2 |
|---|---|---|---|---|---|---|---|
| case 2, none | bd_now | 41% | 35% | 19% | 5.0% | 0.1% | 0 |
| case 2, none | shear diag S | 13% | 0.1% | 56% | 14% | 16% | 0.7% |
| case 2, pde_diagonal | bd_now | 62% | 31% | 0.6% | 0.3% | 4.6% | 0.6% |
| case 3, none | bd_now | 53% | 42% | 4.7% | 0.1% | 0.1% | 0.1% |
| case 3, none | shear diag S | 39% | 0 | 27% | 7.3% | 26% | 1.0% |
| case 3, pde_diagonal | bd_now | 43% | 57% | 0 | 0 | 0 | 0.1% |
| case 3, pde_diagonal | shear diag S | 44% | 53% | 0 | 0 | 2.0% | 0.4% |

`bd_wood` gives the same shares as `bd_now` to within 0.1% (its `M` differs only on the data modes). The model-error split at the d-states (`z − z*` on `S` at the truth, 4 transducers) is 17% in range for case 2 `none`, 3.1% for case 3 `none`, and under 0.1% for both `pde_diagonal` iterates, including case 2's drifted 8.6%.

Reading [P, I]:

- **Woodbury cuts the joint κ⁺ 31–38× at `c₀` and at the mild truth, 3× at the ring's truth, and 29–31× at the `none` iterates.** What's left at a and b is the model-block bound: `λ_min` = 7e-4 under every block-diagonal `M` is `1 − √(1−μ_min)`.
- **Shear plus `diag(S)` takes the joint κ⁺ to about 230 while it's fresh, a further 12× below Woodbury. At the 3000 m/s ring its gain falls to 1.7× over Woodbury**, as JBP's pilot found. Its `λ_max` jumps from 79 to 3.9e3, because the stale `H_uu⁻¹H_uz` no longer cancels the coupling.
- **Under every block-diagonal `M`, 92–100% of the d-states' error lies at eigenvalues at or below 1e-2 of the bulk (null space or model-block modes), and 0–5% in the wavefield bulk.** Near-resonant `H_uu` modes don't hold the error. The fresh-at-`c₀` shear moves 16–26% of the `none` iterates' error into the bulk, but not `pde_diagonal`'s, which is already almost all null.
- **The shift doesn't help at tier 0 either**: `+0.2` gains 2× over `bd_now` everywhere, which is 15–17× short of Woodbury at a and b, and it loses to Woodbury at the ring.


## 5. #98: range(S)/null(S) split of the case-3 plateau

Unit problem (`truth_problem`: overdensity +120 m/s, r 12 mm, 40 kHz, 8 transducers, 20² + PML 12, float64, inverse crime, regulariser off, `w_p = w_d = 1`), case 3 (`u` initialised to the true wavefield, homogeneous initial model) [P, `case3_split.py`]. Dense Gauss-Newton `S` in `c` (interior cells) from per-shot Jacobians of the production residuals. Shares of `‖c − c*‖²` on the eigenvectors of `S` at the true model, with `rank(S)` = 63 of 400 at every threshold from 1e-6 to 1e-10, and of `‖H_zz^½(c − c*)‖²` on `μ`'s:

| Preconditioner | iter | c err | u err | in range(S) | in null(S) | on μ > 1e-2 | on μ > 1e-6 (H_zz metric) |
|---|---|---|---|---|---|---|---|
| (start) | 0 | 3.25% | 0 | 84% | 16% | 77% | 85% |
| none | 50 | 1.46% | 1.14% | 37% | 63% | 2.2% | 45% |
| none | 200 | 1.25% | 0.40% | 19% | 81% | 0.27% | 25% |
| none | 1000 | 1.25% | 0.39% | 19% | 81% | 0.26% | 25% |
| pde_diagonal | 50 | 0.43% | 0.031% | 1.3% | 98.7% | 0.01% | 1.8% |
| pde_diagonal | 200 | 0.43% | 0.031% | 1.2% | 98.8% | 0.01% | 1.6% |
| pde_diagonal | 1000 | 0.43% | 0.030% | 1.0% | 99.0% | 0.01% | 1.3% |

With `S` at the iterate instead, the range share is 34% (none) and 1.1% (`pde_diagonal`) at 1000. The iterate's `S` has a few more tiny eigenvalues (rank 82 at 1e-10).

Reading [P, I]:

- **Both plateaus are null-space plateaus.** Since the start, the range part of the error has fallen 30× in energy without a model preconditioner and 4.8e3× with `pde_diagonal`. The null part has fallen 1.3× and 9× (to 1.12% and 0.43% of `‖c*‖`). `null(S)` at the truth is a linearisation, so a path can still move along it, and `pde_diagonal`'s path moves further. That is #98's "plateau": what's left is the part the linearised data can't see.
- **The range part left at `none`'s plateau lies on tiny `μ`** (1e-6 to 1e-2), the shear plus `diag(S)` target. But it is 19% of an error that is 81% null, so even an exact model-block preconditioner would move `none`'s plateau from 1.25% to about 1.12%, and `pde_diagonal`'s not at all.
- **For #113:** a better model preconditioner can't lower case 3's plateau with `pde_diagonal` on. What lowers it is what fixes `null(S)`: more data (transducers, frequencies) or a regulariser. #113's comparisons should report the null share alongside `c err`.
- **Case 2's drift is in `null(S)` too.** On tier 0 (4 transducers), case 2 with `pde_diagonal` drifts to 8.6% after 200 iterations, and under 0.1% of that error lies in `range(S)` at the truth (§4).
- #93 reported `none` at 200 iterations as 2.62%. HEAD gives 1.25%, as #97's re-measurement found [R: data-weight-sweep.md].

## 6. λ̃₀ on the current default (#132, #86)

Current default (125² + PML 15 at 2 mm; 249² + PML 30 at 1 mm; order 4; 76 transducers; inverse crime; `w_p = w_d = 1`), warm start at `c₀`, per shot [P, `tier1.py lamtilde`]:

| f | h | λ̃₀ min | median | max | data outliers `1 + τy`, top (median shot) | weakest (median shot) |
|---|---|---|---|---|---|---|
| 40 kHz | 2 mm | 2.11e-3 | 2.22e-3 | 2.42e-3 | 451 | 2.5 |
| 40 kHz | 1 mm | 2.17e-3 | 2.25e-3 | 2.51e-3 | 445 | 2.4 |
| 80 kHz | 2 mm | 3.64e-4 | 4.00e-4 | 4.61e-4 | 2.5e3 | 477 |
| 80 kHz | 1 mm | 3.97e-4 | 4.28e-4 | 5.01e-4 | 2.3e3 | 504 |
| 160 kHz | 2 mm | 4.38e-5 | 5.10e-5 | 5.83e-5 | 2.0e4 | 4.8e3 |
| 160 kHz | 1 mm | 5.30e-5 | 6.13e-5 | 6.84e-5 | 1.6e4 | 4.4e3 |

Reading [P, I]:

- **Grid-independent to 1–20%**, as ADR-0002 intends. 160 kHz at 2 mm is 4.7 points per wavelength, so its 20% gap to 1 mm is partly dispersion.
- **Not frequency-independent.** λ̃₀ falls 5.5× from 40 to 80 kHz and 7.8× from 80 to 160 kHz, 44× in all. For #86 this is PW's trigger for option 3 (a target λ̃, ADR-0002 amendment) over a fixed `w_d/w_p`, once a multi-band schedule (#143) spans more than one octave. One band at 80 kHz doesn't need it.
- **PW §3's mapping shifts by 1.9× at 80 kHz:** `w_d/w_p ≈ λ̃₀/λ̃` with λ̃₀ = 4.0e-4, so λ̃ = 1 needs `w_d ≈ 4e-4` (PW: 2.1e-4). PW's #80 sweep values (`w_d` from 10 to 1e-5) still bracket it, so #80's list doesn't change, only its λ̃ labels (×1.9).
- **At 40 kHz the weakest data mode is at 2.4× the bulk**, so the 40 kHz band is already near PW's balanced regime for some modes, and `S` weights those at `τy/(1+τy)` ≈ 0.6.

## 7. How it decides

| Observation (JBP §8) | Measured | Decision |
|---|---|---|
| Model error mostly in `null(S)` at #98's plateau | **Yes**: 81% (`none`), 99% (`pde_diagonal`), unit problem (§5) | No preconditioner helps that error; frequencies, acquisition or a regulariser (#141, #143) |
| `λ_max` of the preconditioned block is data outliers, and many | **Yes at `c₀`**: 75 per shot to 2.6e3 at 80 kHz, 2e4 at 160 kHz (§3, §6) | **Candidate 2 (Woodbury) first** |
| Outliers track moved cells | **Yes**, one for one (§3) | JBP says shift (1), then refresh (4). The shift keeps the moved-cell outliers and costs 3–4× at `c₀`. Refresh, after Woodbury |
| `κ⁺` set by small `μ`, with shear lifting it at (b), (c) | Set by small `μ`: yes. Lifted by shear: ~10× over the block bound on the family, holds at (b); **none on the coarse default** (9.7e9 against 9.9e9) | Not shear + `diag(S)` on the default. On tier 0 it lifts fresh (224 against 2.8e3 for Woodbury) |
| Shear gain vanishes at (c) | No gain to lose on the coarse default. On tier 0 it falls to 1.7× over Woodbury at the 3000 m/s ring (state b; no (c) on tier 0) | Drop shear for now |
| `μ` spread wide and low-rank fits | Wide (10 decades), not low-rank at 76 transducers (rank 3500/3969); low-rank (63) at 8 | Dense `S` or probing only for the range part, after the null-space work; tier 2 needed at 2 mm |
| `H_uu` near-resonant modes hold most `u` error under `M` | **No**: 0–5% of the d-states' error is in the bulk or above under any block-diagonal `M`; the rest is null or below 1e-2 (§4) | Not shift, deflation or Born |

## 8. Where tier 2 is needed, and limits

- **The full default at 2 mm (155² nodes, 15625 cells, 76 shots) wasn't measured**, as #131 asked. Three rows need it: `μ`'s spread and rank at 2 mm (2× more cells than data pairs, so `null(S)` should reopen); the wavefield block at the skull at 2 mm (JBP found it flat in resolution on the old default, 1.16e5 → 1.57e5); and the joint `M^THM` with Woodbury at 2 mm.
- **Joint spectra are tier 0 only** (4 transducers, 28²). Tier 1 reports blocks and the exact-block bound, not `M^THM` of the coupled matrix.
- **State (c) is record 0002's model on the current operator**, not a state the current solver reached. Its `u = A(c)⁻¹q` has `r = 0`, unlike a real iterate.
- **Case 3 of #98 is the unit problem only** (8 transducers, 40 kHz). Its null share depends on the transducer count: the coarse default at 76 transducers has `null(S)` of 450 of 3969 cells against 337 of 400 here.
- **Gauss-Newton only at tier 1.** Second-order terms enter tier 0's d-states only.
- **All of this is the inverse crime.** Under independent observations `r ≠ 0` at the truth.

## Scripts

`research/scratch/` (run with `uv run python research/scratch/<script>`):

- `jsm.py`: closed-form blocks (`Setting`), `μ` and spectrum summaries, matrix-free wavefield block.
- `tier0.py N_TR`: dense autograd Hessians, every `M`, error projection → `results/tier0_4.jsonl`.
- `tier1.py family N_INT PML N_TR | coarse | lamtilde H_MM` → `results/t1_*.jsonl`, `results/lamtilde_*.jsonl`.
- `case3_split.py unit 1000`: #98's split → `results/case3_unit.jsonl`.
- `summarise.py`: tables from the tier-1 JSON lines.
