# -*- coding: utf-8 -*-
"""Dialogue and sentence length in the analysis sample.

Dialogue share as a covariate   measure ~ genre + log(1 + T) + dialogue share (characters inside quotation marks
                                divided by all characters without spaces; data/matching_pool/text_features.csv).
                                Decision rule as in the main analysis; Cliff's delta and its book-level interval do
                                not depend on the covariates.
Reduction of the coefficient    beta without the covariate - beta with it, with a book-level bootstrap percentile
                                interval (2,000 resamples, seed 42); as a share of beta without the covariate where
                                the interval of that beta excludes 0.
Texts without quotation marks   the texts that hold no quotation mark; decision rule as in the main analysis.
Words per sentence              the sample is divided into thirds by the trajectory words per sentence (cut points
                                from both genres together); Cliff's delta of global resonance with its book-level
                                interval in each third.

Run from the repository root:
    python code/17_dialogue.py > outputs/dialogue_log.txt
Writes outputs/tables/dialogue_covariate.csv, dialogue_reduction.csv, texts_without_dialogue.csv and
global_resonance_by_words_per_sentence.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import ROOT, MODELS, MEASURES, load_texts, measures_frame, book_draws, decision_table, delta_with_book_ci, cliffs_delta

N_BOOT_REDUCTION = 2000


def genre_coefficients(y, flash, logn, dialogue):
    """Genre coefficient of y ~ genre + log(1 + T), and of the same model with the dialogue share added."""
    X0 = np.c_[np.ones(len(y)), flash, logn]
    X1 = np.c_[X0, dialogue]
    return np.linalg.lstsq(X0, y, rcond=None)[0][1], np.linalg.lstsq(X1, y, rcond=None)[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    feats = pd.read_csv(os.path.join(ROOT, "data", "matching_pool", "text_features.csv"))[["genre", "row", "dialogue_share", "quotation_marks_per_100_words"]]
    cov, red, nodial, thirds = [], [], [], []
    for label, _ in MODELS:
        df = measures_frame(load_texts(label, synthetic=args.synthetic), label, check=not args.synthetic)
        df = df.merge(feats, on=["genre", "row"], how="left").reset_index(drop=True)
        assert len(df) == 758 and df.dialogue_share.notna().all()
        draws = book_draws(df)
        # covariate
        t = decision_table(df, draws, covars="log_n_sent + dialogue_share")
        t.insert(0, "encoder", label); cov.append(t)
        print(f"{label}: with the dialogue share as a covariate, criteria met: {', '.join(t.measure[t.distinguishable])}", flush=True)
        # reduction of the coefficient
        small = book_draws(df, n=N_BOOT_REDUCTION)
        for m in MEASURES:
            ok = np.isfinite(df[m].values)
            y, f, ln, dl = df[m].values.astype(float), df.is_flash.values.astype(float), df.log_n_sent.values, df.dialogue_share.values
            b0, b1 = genre_coefficients(y[ok], f[ok], ln[ok], dl[ok])
            boot = []
            for a, b in small:
                i = np.concatenate([a, b]); i = i[ok[i]]
                boot.append(genre_coefficients(y[i], f[i], ln[i], dl[i]))
            boot = np.array(boot); share = (boot[:, 0] - boot[:, 1]) / boot[:, 0]
            diff_lo, diff_hi = np.percentile(boot[:, 0] - boot[:, 1], [2.5, 97.5])
            b0_lo, b0_hi = np.percentile(boot[:, 0], [2.5, 97.5])
            given = b0_lo > 0 or b0_hi < 0                    # the ratio is given where the interval of its denominator excludes 0
            lo, hi = np.percentile(share, [2.5, 97.5]) if given else (np.nan, np.nan)
            red.append({"encoder": label, "measure": m, "beta_without_dialogue": b0, "beta_with_dialogue": b1,
                        "beta_without_CI_low": b0_lo, "beta_without_CI_high": b0_hi,
                        "difference": b0 - b1, "difference_CI_low": diff_lo, "difference_CI_high": diff_hi,
                        "reduction": (b0 - b1) / b0 if given else np.nan, "reduction_CI_low": lo, "reduction_CI_high": hi,
                        "resamples_with_opposite_sign_of_beta": float(np.mean(np.sign(boot[:, 0]) != np.sign(b0)))})
        # texts without dialogue
        d0 = df[(df.dialogue_share == 0) & (df.quotation_marks_per_100_words == 0)].reset_index(drop=True)
        n_ff, n_pp = int((d0.is_flash == 1).sum()), int((d0.is_flash == 0).sum())
        t = decision_table(d0, book_draws(d0)); t.insert(0, "encoder", label)
        nodial.append(t)
        print(f"{label}: texts without quotation marks, FF {n_ff}, PP {n_pp}", flush=True)
        # thirds of the trajectory words per sentence
        cuts = df.wps_traj.quantile([1 / 3, 2 / 3]).values
        df["third"] = np.digitize(df.wps_traj.values, cuts, right=True)       # 0, 1, 2
        for k, name in enumerate(["lowest third", "middle third", "highest third"]):
            d = df[df.third == k].reset_index(drop=True)
            obs, lo, hi = delta_with_book_ci(d, "global_resonance", book_draws(d))
            thirds.append({"encoder": label, "third": name, "wps_from": d.wps_traj.min(), "wps_to": d.wps_traj.max(),
                           "n_FF": int((d.is_flash == 1).sum()), "n_PP": int((d.is_flash == 0).sum()),
                           "cliffs_delta": obs, "book_CI_low": lo, "book_CI_high": hi})
    pd.concat(cov).to_csv(os.path.join(args.out, "dialogue_covariate.csv"), index=False)
    pd.DataFrame(red).to_csv(os.path.join(args.out, "dialogue_reduction.csv"), index=False)
    pd.concat(nodial).to_csv(os.path.join(args.out, "texts_without_dialogue.csv"), index=False)
    pd.DataFrame(thirds).to_csv(os.path.join(args.out, "global_resonance_by_words_per_sentence.csv"), index=False)
    share = feats.merge(df[["genre", "row"]], on=["genre", "row"])
    print("dialogue share in the sample:", share.groupby("genre").dialogue_share.agg(["median", lambda x: float((x == 0).mean())]).to_dict())
    print("written", args.out)


if __name__ == "__main__":
    main()
