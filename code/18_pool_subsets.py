# -*- coding: utf-8 -*-
"""Two matchings on subsets of the texts eligible for matching (measures from data/matching_pool/pool_measures.csv).

Segmentation agreement   only the eligible texts whose source-text and trajectory sentence counts are equal; the
                         matching of the main analysis (source-text length grid 2 x 1.5) is drawn 1,000 times
                         (seeds 1-1000) within this subset.
Book bootstrap           the books of each genre among the eligible texts are drawn with replacement, as many as the genre
                         has; the matching of the main analysis is applied to the texts of the drawn books and Cliff's
                         delta is computed; 1,000 resamples; 2.5-97.5% interval. A book drawn twice enters twice.
Per draw and measure: Cliff's delta, the BH-adjusted book-clustered regression p and whether delta and beta share a
sign (the regression criteria of 11_matching_pool_analyses.py).

Run from the repository root:
    python code/18_pool_subsets.py > outputs/pool_subsets_log.txt
Writes outputs/tables/matching_within_segmentation_agreement.csv and pool_book_bootstrap.csv.
"""
import os, sys, argparse, importlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import ROOT, MODELS, MEASURES, cliffs_delta, stratified_match
pool_analyses = importlib.import_module("11_matching_pool_analyses")
frame, draw_stats, repeated, summarise = pool_analyses.frame, pool_analyses.draw_stats, pool_analyses.repeated, pool_analyses.summarise



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--pool", default="data/matching_pool")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--n_draws", type=int, default=1000)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pm = pd.read_csv(os.path.join(args.pool, "pool_measures.csv"))
    corpus = pd.read_csv(os.path.join(ROOT, "data", "corpus_table.csv"), low_memory=False)
    meta = corpus[["genre", "row", "book_title", "author", "n_sent_source", "wps_source", "n_sent_traj", "wps_traj"]]
    sample = pd.read_csv(os.path.join(ROOT, "data", "sample_rows.csv"))
    sample_rows = set(zip(sample.genre, sample.row))
    pool = {}
    for g in ["FlashFiction", "ProsePoem"]:
        c = corpus[corpus.genre == g].reset_index(drop=True)
        pool[g] = c[(c.n_sent_source >= 5) & (c.n_sent_traj >= 5)].copy()
        pool[g]["book"] = g + "|" + pool[g].book_title.astype(str)
    agree = {g: p[p.n_sent_source == p.n_sent_traj] for g, p in pool.items()}
    print("eligible texts:", {g: len(p) for g, p in pool.items()}, "| with equal sentence counts:", {g: len(p) for g, p in agree.items()}, flush=True)
    books = {g: [v for _, v in sorted(p.groupby("book").indices.items())] for g, p in pool.items()}      # positions
    resampled = []
    for i in range(args.n_boot):
        rng = np.random.default_rng([2028, i]); part = {}
        for g in ["FlashFiction", "ProsePoem"]:
            k = rng.integers(0, len(books[g]), len(books[g]))
            part[g] = pool[g].iloc[np.concatenate([books[g][j] for j in k])].reset_index(drop=True)
        resampled.append(stratified_match(part["FlashFiction"], part["ProsePoem"], seed=i, s_col="n_sent_source", d_col="wps_source")[["genre", "row"]])
    agreement, boot = [], []
    for label, _ in MODELS:
        meas = frame(pm, meta, label, "trajectory", "as_embedded", only_sample=False)
        if args.synthetic:
            rng = np.random.default_rng(7)
            for m in MEASURES:
                meas[m] = rng.standard_normal(len(meas))
        ref = meas[meas.in_sample]
        ref_sign = {m: np.sign(cliffs_delta(ref[m][ref.is_flash == 1].dropna(), ref[m][ref.is_flash == 0].dropna())) for m in MEASURES}
        # matching within the texts whose two sentence counts agree
        d = repeated(agree, meas, "n_sent_source", "wps_source", 2, 1.5, list(range(1, args.n_draws + 1)), sample_rows)
        rows = summarise(d, ref_sign, label, "segmentation agreement, source-length grid 2 x 1.5")
        for r in rows:
            r["median_texts_per_genre"] = float(d.n.median() / 2)
        agreement += rows
        # books of the eligible texts resampled within genre, then matched again
        x = pd.DataFrame([{"n": len(m) // 2, **{q: cliffs_delta(d[q][(d.is_flash == 1) & np.isfinite(d[q])], d[q][(d.is_flash == 0) & np.isfinite(d[q])]) for q in MEASURES}}
                          for m in resampled for d in [m.merge(meas, on=["genre", "row"])]])
        for q in MEASURES:
            boot.append({"encoder": label, "measure": q, "resamples": len(x), "median_delta": x[q].median(),
                         "CI_low": x[q].quantile(.025), "CI_high": x[q].quantile(.975), "texts_per_genre_median": x.n.median(),
                         "texts_per_genre_min": int(x.n.min()), "texts_per_genre_max": int(x.n.max())})
        print(label, "done", flush=True)
    pd.DataFrame(agreement).to_csv(os.path.join(args.out, "matching_within_segmentation_agreement.csv"), index=False)
    pd.DataFrame(boot).to_csv(os.path.join(args.out, "pool_book_bootstrap.csv"), index=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
