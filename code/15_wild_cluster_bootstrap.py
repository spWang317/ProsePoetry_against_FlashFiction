# -*- coding: utf-8 -*-
"""Wild cluster bootstrap of the genre coefficient, with books as clusters.

Model, per encoder and measure: measure ~ genre + log(1 + T), ordinary least squares, CR1 cluster-robust variance.
Test of the genre coefficient = 0 by the wild cluster restricted bootstrap: the model is fitted without the genre
term, each bootstrap sample is the restricted fitted value plus the restricted residual multiplied by one
Rademacher weight (+1 or -1) per book, and the CR1 t statistic of the genre coefficient is recomputed.
p = (1 + number of bootstrap samples with |t*| >= |t|) / (1 + B), B = 9,999, seed 42.
Both p values (CR1 with a t distribution of G - 1 degrees of freedom, and wild bootstrap) are adjusted over the five
measures of an encoder by the Benjamini-Hochberg method. The book-level interval of Cliff's delta is read from
outputs/tables/genre_differences_book_level.csv (main analysis), so that the decision rule can be stated with
either p.

Run from the repository root:
    python code/15_wild_cluster_bootstrap.py > outputs/wild_cluster_bootstrap_log.txt
Writes outputs/tables/wild_cluster_bootstrap.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import ROOT, MODELS, MEASURES, SEED, load_texts, measures_frame, cluster_ols

N_WILD = 9999


def cr1_t(X, Y, onehot, col=1):
    """CR1 t statistics of coefficient `col` for every row of Y (one row = one sample of the dependent variable).
    X: (N, K); Y: (B, N); onehot: (N, G) cluster indicator."""
    N, K = X.shape; G = onehot.shape[1]
    bread = np.linalg.inv(X.T @ X)
    beta = Y @ X @ bread                                  # (B, K)
    U = Y - beta @ X.T                                    # residuals (B, N)
    S = np.stack([(U * X[:, k]) @ onehot for k in range(K)], axis=2)      # cluster scores (B, G, K)
    meat = np.einsum("bgk,bgl->bkl", S, S)
    V = np.einsum("ik,bkl,lj->bij", bread, meat, bread) * (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    return beta[:, col], beta[:, col] / np.sqrt(V[:, col, col])


def wild_p(y, flash, logn, clusters, n_boot=N_WILD, seed=SEED, chunk=1000):
    """Observed coefficient, CR1 t, CR1 p (t with G - 1 df) and the wild cluster restricted bootstrap p."""
    g = pd.factorize(clusters)[0]; G = g.max() + 1
    onehot = np.zeros((len(y), G)); onehot[np.arange(len(y)), g] = 1.0
    X = np.c_[np.ones(len(y)), flash, logn]
    b, t = cr1_t(X, y[None, :], onehot)
    Xr = X[:, [0, 2]]                                     # restricted model: no genre term
    fit_r = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    res_r = y - fit_r
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, n_boot, chunk):
        n = min(chunk, n_boot - start)
        w = rng.choice([-1.0, 1.0], size=(n, G))
        _, ts = cr1_t(X, fit_r[None, :] + res_r[None, :] * w[:, g], onehot)
        count += int(np.sum(np.abs(ts) >= abs(t[0]) - 1e-12))
    return b[0], t[0], 2 * t_dist.sf(abs(t[0]), G - 1), (1 + count) / (1 + n_boot), G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--n_boot", type=int, default=N_WILD)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    main_table = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "genre_differences_book_level.csv"))
    main_table = main_table[main_table.variant == "main"].set_index(["encoder", "measure"])
    rows = []
    for label, _ in MODELS:
        df = measures_frame(load_texts(label, synthetic=args.synthetic), label, check=not args.synthetic)
        part = []
        for m in MEASURES:
            d = df[np.isfinite(df[m])]
            b, t, p_cr1, p_wild, G = wild_p(d[m].values.astype(float), d.is_flash.values.astype(float),
                                            d.log_n_sent.values, d.book.values, n_boot=args.n_boot)
            if not args.synthetic:     # the CR1 statistic computed here is the one of the main analysis
                b_ref, _, _, p_ref = cluster_ols(df, m)
                assert abs(b - b_ref) < 1e-10 and abs(p_cr1 - p_ref) < 1e-8, (label, m, p_cr1, p_ref)
            part.append({"encoder": label, "measure": m, "n": len(d), "books": G, "beta": b, "t_CR1": t,
                         "p_CR1": p_cr1, "p_wild": p_wild})
        part = pd.DataFrame(part)
        part["p_CR1_BH"] = multipletests(part.p_CR1.values, method="fdr_bh")[1]
        part["p_wild_BH"] = multipletests(part.p_wild.values, method="fdr_bh")[1]
        for i, r in part.iterrows():
            ref = main_table.loc[(label, r.measure)]
            ci_out = bool(ref.book_CI_low > 0 or ref.book_CI_high < 0)
            same = bool(np.sign(ref.cliffs_delta) == np.sign(r.beta))
            part.loc[i, "cliffs_delta"] = ref.cliffs_delta
            part.loc[i, "book_CI_excludes_zero"] = ci_out
            part.loc[i, "criteria_met_with_CR1"] = bool(ci_out and same and r.p_CR1_BH < 0.05)
            part.loc[i, "criteria_met_with_wild"] = bool(ci_out and same and r.p_wild_BH < 0.05)
            if not args.synthetic:
                assert part.loc[i, "criteria_met_with_CR1"] == bool(ref.distinguishable), (label, r.measure)
        rows.append(part)
        print(label, part[["measure", "p_CR1_BH", "p_wild_BH", "criteria_met_with_CR1", "criteria_met_with_wild"]].to_string(index=False), flush=True)
    out = pd.concat(rows)
    out.to_csv(os.path.join(args.out, "wild_cluster_bootstrap.csv"), index=False)
    print("decisions that differ between the two p values:", int((out.criteria_met_with_CR1 != out.criteria_met_with_wild).sum()))
    print("written", args.out)


if __name__ == "__main__":
    main()
