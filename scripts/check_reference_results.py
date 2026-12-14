#!/usr/bin/env python3
"""Check that key generated result tables exist and report numerical differences."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

PAIRS = [
    ("reference_results/contextual/consensus_cross_dataset_summary.csv", "results/WISCA_Q1_Analysis_WISCA_H_Ablation/tables/consensus_cross_dataset_summary.csv"),
    ("reference_results/mechanism/mechanism_stability_summary.csv", "results/WISCA_Q1_Analysis_WISCA_H_Ablation/tables/mechanism_stability_summary.csv"),
    ("reference_results/extended/prototype_consistency_by_dataset.csv", "results/WISCA_Q1_Extended_Analysis/tables/prototype_consistency_by_dataset.csv"),
]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', default='.')
    args=parser.parse_args()
    root=Path(args.root)
    failed=False
    for ref_rel, got_rel in PAIRS:
        ref_path=root/ref_rel; got_path=root/got_rel
        print(f'\n{got_rel}')
        if not got_path.exists():
            print('  MISSING'); failed=True; continue
        ref=pd.read_csv(ref_path); got=pd.read_csv(got_path)
        common=[c for c in ref.columns if c in got.columns and pd.api.types.is_numeric_dtype(ref[c]) and pd.api.types.is_numeric_dtype(got[c])]
        if len(ref)!=len(got):
            print(f'  row count differs: reference={len(ref)} generated={len(got)}'); failed=True; continue
        diffs=[]
        for c in common:
            a=ref[c].to_numpy(dtype=float); b=got[c].to_numpy(dtype=float)
            mask=np.isfinite(a)&np.isfinite(b)
            if mask.any(): diffs.append(np.max(np.abs(a[mask]-b[mask])))
        print(f'  max numeric absolute difference: {max(diffs) if diffs else 0.0:.6g}')
    raise SystemExit(1 if failed else 0)

if __name__=='__main__': main()
