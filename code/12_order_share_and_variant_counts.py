# -*- coding: utf-8 -*-
"""Counts and ratios read off the outputs of the scripts 06, 07 and 11 (Table 2c, Supplementary Tables S6c and S7).

1. Share of the genre coefficient that belongs to the order component: the regression coefficients of
   sentence_order_shuffle.csv (measure ~ genre + log(1 + T), same texts) add up exactly (observed = order-free +
   order component), so the share is their ratio. It is a share of the length-adjusted coefficient, not of Cliff's
   delta, and it is given only where the two components have the same sign (otherwise the ratio is not a share).
2. Per measure, over all variants that keep the measure in its own place (genre_differences_book_level.csv,
   measure_definitions.csv, pool_genre_differences.csv): how many cells have the sign of the main analysis,
   how many pass the decision rule, and for the cells that do not pass, whether the book-level interval excludes 0
   on the side of the main analysis. Variants that change only the regression (cluster unit, covariates) have the
   interval of the main analysis, so the number of distinct intervals is given as well, and the sign count is also
   given over the variants in which the effect size is recomputed.
3. Texts per book in the analysis sample.
Run from the repository root:
    python code/12_order_share_and_variant_counts.py > outputs/order_share_and_variant_counts_log.txt
Writes outputs/tables/order_share.csv, outputs/tables/variant_counts.csv, outputs/tables/texts_per_book.csv.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import MODELS, MEASURES, load_texts, measures_frame

OUT = "outputs/tables"

# 1. order share
b = pd.read_csv(os.path.join(OUT, "sentence_order_shuffle.csv"))
assert np.allclose(b.observed_beta, b.order_free_beta + b.order_component_beta, rtol=0, atol=1e-10)
same_side = np.sign(b.order_free_beta) == np.sign(b.order_component_beta)
b["order_share_of_beta"] = np.where(same_side, b.order_component_beta / b.observed_beta, np.nan)
s = b[["encoder", "measure", "observed_beta", "order_free_beta", "order_component_beta", "order_share_of_beta",
       "observed_distinguishable", "order_free_distinguishable", "order_component_distinguishable"]]
s.to_csv(os.path.join(OUT, "order_share.csv"), index=False)
print(s.round(4).to_string(index=False))

# 2. cell counts
a = pd.read_csv(os.path.join(OUT, "genre_differences_book_level.csv"))
f = pd.read_csv(os.path.join(OUT, "measure_definitions.csv")).rename(columns={"analysis": "variant"})
g = pd.read_csv(os.path.join(OUT, "pool_genre_differences.csv"))
cells = pd.concat([a, f, g], ignore_index=True)
main = a[a.variant == "main"].set_index(["encoder", "measure"]).cliffs_delta
cells["main_sign"] = [np.sign(main[(e, m)]) for e, m in zip(cells.encoder, cells.measure)]
cells["same_sign"] = np.sign(cells.cliffs_delta) == cells.main_sign
cells["ci_excludes_zero"] = np.where(cells.main_sign > 0, cells.book_CI_low > 0, cells.book_CI_high < 0)   # on the side of the main analysis
cells["interval"] = cells.book_CI_low.round(12).astype(str) + "|" + cells.book_CI_high.round(12).astype(str)
cells["p_below"] = cells.p_BH < 0.05
# variants that change only the regression keep the effect size and interval of the main analysis
REGRESSION_ONLY = ["cluster_by_author", "spline_covariates", "curvature given global resonance",
                   "transition volatility given mean neighbouring similarity"]
assert set(REGRESSION_ONLY) <= set(cells.variant)
cells["delta_recomputed"] = ~cells.variant.isin(["main"] + REGRESSION_ONLY)
for (e, m), c in cells[~cells.delta_recomputed].groupby(["encoder", "measure"]):
    assert np.allclose(c.cliffs_delta, main[(e, m)], rtol=0, atol=1e-12), (e, m)
rows = []
for m in MEASURES:
    for enc in ["all"] + [l for l, _ in MODELS]:
        c = cells[(cells.measure == m) & ((cells.encoder == enc) if enc != "all" else True)]
        fail = c[~c.distinguishable]
        rc = c[c.delta_recomputed]
        rows.append({"measure": m, "encoder": enc, "cells": len(c), "same_sign_as_main": int(c.same_sign.sum()),
                     "cells_with_recomputed_delta": len(rc), "same_sign_among_recomputed": int(rc.same_sign.sum()),
                     "pass": int(c.distinguishable.sum()), "ci_excludes_zero": int(c.ci_excludes_zero.sum()),
                     "adjusted_p_below_0.05": int(c.p_below.sum()), "fail": len(fail),
                     "fail_with_ci_excluding_zero": int(fail.ci_excludes_zero.sum()),
                     "fail_distinct_intervals": int(fail.groupby("encoder").interval.nunique().sum()),
                     "fail_distinct_intervals_excluding_zero": int(fail[fail.ci_excludes_zero].groupby("encoder").interval.nunique().sum()),
                     "fail_with_p_below_0.05": int(fail.p_below.sum())})
k = pd.DataFrame(rows)
k.to_csv(os.path.join(OUT, "variant_counts.csv"), index=False)
print(k.to_string(index=False))
print("variants counted:", sorted(cells.variant.unique()))

# 3. texts per book
d = measures_frame(load_texts(MODELS[0][0], synthetic=False), MODELS[0][0], check=True)
t = d.groupby("genre").agg(texts=("book", "size"), books=("book", "nunique"), authors=("author", "nunique"))
t["texts_per_book"] = t.texts / t.books
t["median_texts_per_book"] = d.groupby(["genre", "book"]).size().groupby("genre").median()
t.to_csv(os.path.join(OUT, "texts_per_book.csv"))
print(t.round(2).to_string())
