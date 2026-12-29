# -*- coding: utf-8 -*-
"""Dependence of the genre differences on single books.

Largest book left out   the book with the most texts in the analysis sample is removed and the decision rule
                        (book-level interval of Cliff's delta, book-clustered regression with BH adjustment over
                        the five measures, same sign) is applied to the remaining texts.
Each book left out      every book is removed in turn; per removal and measure: Cliff's delta, the BH-adjusted
                        book-clustered regression p and whether delta and beta share a sign (the regression
                        criteria used for the repeated draws; no bootstrap per removal).
                        Summary per encoder and measure: range of delta, number of removals in which delta changes
                        sign, number of removals in which the regression criteria give a decision different from
                        that of the whole sample, range of the adjusted p.

Run from the repository root:
    python code/16_leave_books_out.py > outputs/leave_books_out_log.txt
Writes outputs/tables/largest_book_left_out.csv, each_book_left_out.csv and each_book_left_out_summary.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import MODELS, MEASURES, load_texts, measures_frame, book_draws, decision_table, cliffs_delta, cluster_ols


def regression_criteria(d):
    """Cliff's delta, BH-adjusted book-clustered p and the regression criteria of the five measures."""
    out, ps, same = {}, [], {}
    for m in MEASURES:
        ok = np.isfinite(d[m])
        out[m + "_delta"] = cliffs_delta(d[m][ok & (d.is_flash == 1)], d[m][ok & (d.is_flash == 0)])
        b, _, _, p = cluster_ols(d, m)
        ps.append(p); same[m] = bool(np.sign(b) == np.sign(out[m + "_delta"]))
    for m, q in zip(MEASURES, multipletests(ps, method="fdr_bh")[1]):
        out[m + "_pBH"] = q; out[m + "_met"] = bool(q < 0.05 and same[m])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    largest, per_book, summary = [], [], []
    for label, _ in MODELS:
        df = measures_frame(load_texts(label, synthetic=args.synthetic), label, check=not args.synthetic).reset_index(drop=True)
        sizes = df.groupby("book").size().sort_values(ascending=False)
        top = sizes.index[0]
        assert sizes.iloc[0] > sizes.iloc[1], "the largest book is not unique"
        d = df[df.book != top].reset_index(drop=True)
        t = decision_table(d, book_draws(d))
        t.insert(0, "encoder", label); t.insert(1, "book_left_out", top); t.insert(2, "texts_left_out", int(sizes.iloc[0]))
        largest.append(t)
        print(f"{label}: largest book ({top.split('|')[0]}, {int(sizes.iloc[0])} texts) left out -> "
              f"criteria met: {', '.join(t.measure[t.distinguishable])}", flush=True)
        whole = regression_criteria(df)
        rows = []
        for book, n in sizes.items():
            r = regression_criteria(df[df.book != book])
            rows.append({"encoder": label, "book_left_out": book, "genre": book.split("|")[0], "texts_left_out": int(n), **r})
        rows = pd.DataFrame(rows); per_book.append(rows)
        for m in MEASURES:
            x = rows[m + "_delta"]; changed = rows[rows[m + "_met"] != whole[m + "_met"]]
            summary.append({"encoder": label, "measure": m, "books": len(rows),
                            "delta_whole_sample": whole[m + "_delta"], "delta_min": x.min(), "delta_max": x.max(),
                            "removals_with_sign_change": int((np.sign(x) != np.sign(whole[m + "_delta"])).sum()),
                            "pBH_whole_sample": whole[m + "_pBH"], "pBH_min": rows[m + "_pBH"].min(), "pBH_max": rows[m + "_pBH"].max(),
                            "regression_criteria_met_whole_sample": whole[m + "_met"],
                            "removals_with_other_decision": len(changed),
                            "texts_of_those_books": ", ".join(str(v) for v in sorted(changed.texts_left_out, reverse=True))})
    pd.concat(largest).to_csv(os.path.join(args.out, "largest_book_left_out.csv"), index=False)
    pd.concat(per_book).to_csv(os.path.join(args.out, "each_book_left_out.csv"), index=False)
    s = pd.DataFrame(summary); s.to_csv(os.path.join(args.out, "each_book_left_out_summary.csv"), index=False)
    print(s.to_string(index=False))
    print("written", args.out)


if __name__ == "__main__":
    main()
