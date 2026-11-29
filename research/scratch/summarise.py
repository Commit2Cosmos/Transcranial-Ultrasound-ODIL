"""Scratch for #131: compact tables from tier1.py's JSON lines.

uv run python research/scratch/summarise.py research/scratch/results/t1_*.jsonl
"""

import json
import sys


def g(x, p=3):
    return f"{x:.{p}g}" if isinstance(x, float) else str(x)


for path in sys.argv[1:]:
    for line in open(path):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if "state" not in d:
            continue
        m = d["mu"]
        print(
            f"\n## {d['problem']} / {d['state']}  N={d['N']} n_z={d['n_z']} "
            f"shots={d['n_shots']}  moved={d['moved_full_nodes']} "
            f"rows(A-A0)={d['rank_A_minus_A0_rows']}  {d.get('note') or ''}"
        )
        print(
            f"  mu: max {g(m['mu_max'])} q99 {g(m['q99'])} >0.5:{m['n_gt_0p5']} "
            f">1e-1:{m['n_gt_1e_1']} >1e-2:{m['n_gt_1e_2']} >1e-4:{m['n_gt_1e_4']} "
            f"rank {m['rank_rel_1e_10']} null {m['null_dim']} "
            f"kappa+mu {g(m['kappa_plus_mu'])} exact-block k+ {g(m['kappa_plus_exact_block'])} "
            f"(mu>1e-2: {g(m.get('kappa_exact_block_mu_gt_0.01', float('nan')))})"
        )
        h = d["Hzz"]
        print(
            f"  Hzz max/min {g(h['max_over_min'])} q99/q01 {g(h['q99'] / h['q01'])}  "
            f"corr(log Hzz, log diagS) {g(d['corr_logHzz_logdiagS'])}"
        )
        for tag in ("fresh", "diagS_c0"):
            e = d[f"shear_diagS_{tag}"]
            print(
                f"  shear+diagS[{tag}]: k+ {g(e['kappa_plus'])} bins99 {e['n_bins99_0p1dec']} "
                f"out lo/hi {e['n_out_lo']}/{e['n_out_hi']}"
            )
        o = d["data_outliers_fresh"]
        print(
            f"  data outliers/shot {o['n_per_shot']} max med {g(o['max_med'])} "
            f"min {g(o['min_all'])} n>2 med {g(o['n_gt2_med'])}  "
            f"lam~ med {g(d['lam_tilde']['med'])}"
        )
        for name, e in d["wavefield_shot0"].items():
            if "top" in e:
                print(
                    f"  wf[{name}]: top {[g(x) for x in e['top']]} bot "
                    f"{[g(x) for x in e['bottom']]} kappa {g(e['kappa'])}"
                )
            else:
                print(
                    f"  wf[{name}]: k+ {g(e['kappa_plus'])} min {g(e['lam_min_pos'])} "
                    f"max {g(e['lam_max'])} n>2 {e['n_gt_2']} n<0.5 {e['n_lt_0p5']} "
                    f"bins99 {e['n_bins99_0p1dec']}"
                )
        if "dz_split_at_state" in d:
            print(
                f"  z err {g(d['z_err_rel'])}  split {json.dumps({k: round(v, 4) for k, v in d['dz_split_at_state'].items()})}"
            )
