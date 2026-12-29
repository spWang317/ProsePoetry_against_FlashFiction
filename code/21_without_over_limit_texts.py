# -*- coding: utf-8 -*-
"""Genre differences without the texts that contain a sentence longer than the input limit of the primary encoder.

data/over_limit_texts.csv (written by requires_source_texts/list_over_limit_texts.py) lists the texts of the
analysis sample that hold at least one trajectory sentence longer than the input limit of ko-sroberta-multitask
(128 tokens); such a sentence is embedded from its first 128 tokens. The decision rule of the main analysis is
applied to the sample without these texts, under each encoder.

Run from the repository root:
    python code/21_without_over_limit_texts.py > outputs/without_over_limit_texts_log.txt
Writes outputs/tables/without_over_limit_texts.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import ROOT, MODELS, load_texts, measures_frame, book_draws, decision_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    over = pd.read_csv(os.path.join(ROOT, "data", "over_limit_texts.csv"))
    drop = set(zip(over.genre, over.row))
    print(f"texts with a sentence over the limit: {len(drop)} ({int(over.n_over_limit.sum())} sentences)")
    tables = []
    for label, _ in MODELS:
        df = measures_frame(load_texts(label, synthetic=args.synthetic), label, check=not args.synthetic)
        keep = ~pd.Series(list(zip(df.genre, df.row))).isin(drop).values
        assert (~keep).sum() == len(drop), "a listed text is not in the analysis sample"
        d = df[keep].reset_index(drop=True)
        t = decision_table(d, book_draws(d)); t.insert(0, "encoder", label); tables.append(t)
        print(f"{label}: n = {len(d)}, criteria met: {', '.join(t.measure[t.distinguishable])}", flush=True)
    pd.concat(tables).to_csv(os.path.join(args.out, "without_over_limit_texts.csv"), index=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
