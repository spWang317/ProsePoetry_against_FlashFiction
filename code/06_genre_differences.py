# -*- coding: utf-8 -*-
"""Genre differences judged at the level of the book, and the variants computed on the embeddings of the sample
(Table 3, Supplementary Tables S2a, S8a-b, S9a-c, S10a-c).

Decision rule, per encoder: the book-level bootstrap 95% CI of Cliff's delta excludes 0, the genre coefficient
of measure ~ genre + log(1 + T), with book-clustered standard errors, has a BH-adjusted p (five measures) below 0.05,
and delta and beta have the same sign (analysis_functions.decision_table).
Variants change one thing each: cluster unit (author), covariates (splines with 4 degrees of freedom each), subset
(texts whose two sentence counts agree, without translated works, prose poems from 2006).
Alternative definitions and added covariates are judged by the same rule with the alternative in the place of the
original measure (BH over the five places):
    displacement between the means of the first k and the last k sentences (k = 2, 3);
    transition volatility as the SD of the neighbouring distances 1 - cos without the log, and with the mean
    neighbouring similarity as a covariate;
    curvature with global resonance as a covariate.
Run from the repository root:
    python code/06_genre_differences.py > outputs/genre_differences_log.txt
Writes outputs/tables/genre_differences_book_level.csv and outputs/tables/measure_definitions.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import MODELS, MEASURES, load_texts, measures_frame, book_draws, decision_table


def extra_measures(t):
    """SD of the neighbouring distances 1 - cos without the log; mean neighbouring similarity;
    distance between the mean of the first k and the last k sentence vectors (k = 2, 3)."""
    e = t["embs"]
    c = np.clip(np.sum(e[:-1] * e[1:], axis=1), -1.0, 1.0)
    out = {"sd_neighbour_distance": np.std(1.0 - c), "mean_neighbour_similarity": np.mean(c)}
    for k in (2, 3):
        out[f"delta_k{k}"] = np.linalg.norm(e[-k:].mean(axis=0) - e[:k].mean(axis=0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tables, extra = [], []
    for label, _ in MODELS:
        texts = load_texts(label, synthetic=args.synthetic)
        df = measures_frame(texts, label, check=not args.synthetic)
        df = pd.concat([df, pd.DataFrame([extra_measures(t) for t in texts])], axis=1)
        isff = df.genre == "FlashFiction"
        variants = {
            "main": (df, "book", "log_n_sent"),
            "cluster_by_author": (df, "author", "log_n_sent"),
            "spline_covariates": (df, "book", "cr(log_n_sent, df=4, constraints='center') + cr(wps_traj, df=4, constraints='center')"),
            "same_segmentation": (df[df.n_sent_source == df["T"]], "book", "log_n_sent"),
            "without_translated": (df[~(isff & (df.nationality != "한국"))], "book", "log_n_sent"),
            "prose_poems_from_2006": (df[isff | (df.year >= 2006)], "book", "log_n_sent"),
        }
        for name, (d, cluster, covars) in variants.items():
            d = d.reset_index(drop=True)
            draws = book_draws(d)
            t = decision_table(d, draws, cluster=cluster, covars=covars)
            t.insert(0, "variant", name); t.insert(1, "encoder", label)
            tables.append(t)
            print(f"{label:24s} {name:28s} n = {len(d)}: distinguishable = {', '.join(t.measure[t.distinguishable])}")
        # alternative definitions and added covariates, whole sample: the alternative takes the place of the measure
        d = df.reset_index(drop=True); draws = book_draws(d)
        base = [(m, m, "log_n_sent") for m in MEASURES]
        for what, slot, col, covars in [("curvature given global resonance", "curvature", "curvature", "log_n_sent + global_resonance"),
                                        ("transition volatility given mean neighbouring similarity", "surprisal_std", "surprisal_std", "log_n_sent + mean_neighbour_similarity"),
                                        ("transition volatility as SD of 1 - cos (no log)", "surprisal_std", "sd_neighbour_distance", "log_n_sent"),
                                        ("displacement between first and last two sentences", "delta", "delta_k2", "log_n_sent"),
                                        ("displacement between first and last three sentences", "delta", "delta_k3", "log_n_sent")]:
            specs = [(slot, col, covars) if m == slot else (m, c, cv) for m, c, cv in base]
            t = decision_table(d, draws, specs=specs)
            t = t[t.measure == slot].copy(); t.insert(0, "analysis", what); t.insert(1, "encoder", label)
            extra.append(t)
    pd.concat(tables).to_csv(os.path.join(args.out, "genre_differences_book_level.csv"), index=False)
    pd.concat(extra).to_csv(os.path.join(args.out, "measure_definitions.csv"), index=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
