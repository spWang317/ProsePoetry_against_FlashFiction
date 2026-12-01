# -*- coding: utf-8 -*-
"""Variance at the level of the book and the author, and the multivariate tests with book-level permutations
(Supplementary Tables S11 and S3).

Variance shares. Each measure is standardised within encoder and fitted as  z ~ genre + log(1 + T) + (1 | book),
    and separately with (1 | author) (REML, Powell optimiser). Reported: the genre coefficient, the variance of the
    random intercept, the residual variance, and the genre variance beta^2 * pi * (1 - pi) (pi = share of flash
    fiction), each as a share of their sum.
Book-level permutations. PERMANOVA and the test of spread: the genre labels of the books are permuted
    (48 flash-fiction books and 197 prose-poetry books kept), 4,999 permutations, seed 42.
Run from the repository root:
    python code/08_variance_shares_and_book_permutation.py > outputs/variance_shares_and_book_permutation_log.txt
Writes outputs/tables/variance_shares.csv and outputs/tables/permanova_book_permutation.csv.
"""
import os, sys, argparse, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import f_oneway
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import ROOT, MODELS, MEASURES, SEED, load_texts, measures_frame

N_PERM = 4999


def variance_shares(df, m, group):
    d = df[np.isfinite(df[m])].copy()
    d["z"] = (d[m] - d[m].mean()) / d[m].std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm("z ~ is_flash + log_n_sent", d, groups=d[group]).fit(reml=True, method="powell")
    b = fit.params["is_flash"]; pi = d.is_flash.mean()
    v_genre, v_group, v_res = b ** 2 * pi * (1 - pi), float(fit.cov_re.iloc[0, 0]), float(fit.scale)
    tot = v_genre + v_group + v_res
    return {"measure": m, "group": group, "beta_genre_sd_units": b, "p_genre": fit.pvalues["is_flash"],
            "var_genre": v_genre, "var_group": v_group, "var_residual": v_res,
            "share_genre": v_genre / tot, "share_group": v_group / tot, "share_residual": v_res / tot,
            "reml_loglik": float(fit.llf), "converged": bool(fit.converged), "boundary_group_variance_zero": v_group < 1e-8}


def pseudo_f(X, lab):
    """Euclidean PERMANOVA pseudo-F (equal to the one-way multivariate ANOVA ratio of sums of squares)."""
    n, g = len(X), 2
    ss_t = ((X - X.mean(0)) ** 2).sum()
    ss_w = sum(((X[lab == k] - X[lab == k].mean(0)) ** 2).sum() for k in (0, 1))
    return ((ss_t - ss_w) / (g - 1)) / (ss_w / (n - g)), (ss_t - ss_w) / ss_t


def spread_f(X, lab):
    d = np.empty(len(X))
    for k in (0, 1):
        d[lab == k] = np.linalg.norm(X[lab == k] - X[lab == k].mean(0), axis=1)
    return f_oneway(d[lab == 0], d[lab == 1]).statistic, d[lab == 1].mean(), d[lab == 0].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    var_rows, perm_rows = [], []
    for label, _ in MODELS:
        df = measures_frame(load_texts(label, synthetic=args.synthetic), label, check=not args.synthetic).reset_index(drop=True)
        for m in MEASURES:
            for group in ("book", "author"):
                var_rows.append({"encoder": label, **variance_shares(df, m, group)})
        # book-level permutation
        X = df[MEASURES].values; X = (X - X.mean(0)) / X.std(0)
        lab = df.is_flash.values
        books = df.book.values
        ub, inv = np.unique(books, return_inverse=True)
        book_lab = np.array([lab[books == b][0] for b in ub])
        F_obs, R2 = pseudo_f(X, lab)
        if not args.synthetic:      # the PERMANOVA with text-level permutations (03_tables.py) has the same pseudo-F
            ref = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "permanova.csv")).set_index("encoder")
            assert abs(F_obs - ref.loc[label, "pseudo_F"]) < 1e-9
        S_obs, mean_ff, mean_pp = spread_f(X, lab)
        rng = np.random.default_rng(SEED)
        ge_f = ge_s = 0
        for _ in range(N_PERM):
            pl = rng.permutation(book_lab)[inv]
            ge_f += pseudo_f(X, pl)[0] >= F_obs
            ge_s += spread_f(X, pl)[0] >= S_obs
        perm_rows.append({"encoder": label, "pseudo_F": F_obs, "R2": R2, "p_book_permutation": (ge_f + 1) / (N_PERM + 1),
                          "spread_F": S_obs, "mean_distance_FF": mean_ff, "mean_distance_PP": mean_pp,
                          "spread_p_book_permutation": (ge_s + 1) / (N_PERM + 1), "n_books_FF": int(book_lab.sum()),
                          "n_books_PP": int((1 - book_lab).sum())})
        print(perm_rows[-1])
    pd.DataFrame(var_rows).to_csv(os.path.join(args.out, "variance_shares.csv"), index=False)
    pd.DataFrame(perm_rows).to_csv(os.path.join(args.out, "permanova_book_permutation.csv"), index=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
