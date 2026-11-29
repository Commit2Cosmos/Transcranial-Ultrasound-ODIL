"""Scratch for #131: compact tables from tier0.py's JSON lines.

uv run python research/scratch/summarise0.py research/scratch/results/tier0_4.jsonl
"""

import json
import sys

for line in open(sys.argv[1]):
    if not line.startswith("{"):
        continue
    d = json.loads(line)
    if "state" not in d:
        print(d)
        continue
    print(
        f"\n## {d['truth']} {d['state']} moved {d['moved_full_cells']} "
        f"rank(AcA0^-1-I) {d['rank_AcA0inv_minus_I']} mu-rank {d['mu']['rank_rel_1e_10']} "
        f"S_exact min/max {d['S_exact_min_eig_over_max']:.2e}"
    )
    for k, v in d.items():
        if isinstance(v, dict) and "kappa_plus" in v:
            print(
                f"  {k:18s} k+ {v['kappa_plus']:.3g} min {v['lam_min_pos']:.3g} "
                f"max {v['lam_max']:.3g} neg {v['n_negative']} null {v['n_null']} "
                f"bins {v['n_bins99_0p1dec']} out {v['n_out_lo']}/{v['n_out_hi']}"
            )
            if "error_by_eig" in v:
                print(
                    "      err:",
                    {kk: round(x, 4) for kk, x in v["error_by_eig"].items()},
                )
    if "dz_split" in d:
        print(
            "  split",
            {k: round(v, 4) for k, v in d["dz_split"].items()},
            f"c err {d['c_err_rel']:.4g} u err {d['u_err_rel_interior']:.4g}",
        )
