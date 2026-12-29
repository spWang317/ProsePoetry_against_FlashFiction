# -*- coding: utf-8 -*-
"""A shuffle that keeps neighbouring sentences together, and an interval for the order share.

Block shuffle   each text is cut into blocks of b consecutive sentences (b = 2 and 3; the last block holds the
                sentences that remain) and the order of the blocks is permuted 1,000 times; inside a block the
                sentences keep their order. delta, sigma_S, kappa and Omega are recomputed (R does not depend on
                order). Per text: the mean over the permutations (block-order-free value) and the observed value
                minus this mean (block-order component). Texts with fewer than 2b sentences are left out.
                Reported as for the full shuffle (07_sentence_order_shuffle.py): Wilcoxon signed-rank test of the
                observed against the block-order-free values within each genre (texts as units, BH over the 8
                tests of an encoder), and the genre difference of the block-order-free value and of the block-order
                component by the decision rule (BH over the four measures). The coefficients of the observed value and
                of the order component of the full shuffle are written for the same texts.
Order share     coefficient of the order component / coefficient of the observed value (full shuffle, values of
                outputs/tables/sentence_order_shuffle_per_text.csv), with a book-level bootstrap percentile
                interval (2,000 resamples, seed 42); given where the interval of the coefficient of the observed value
                excludes 0. The intervals of the two coefficients are written as well.

Run from the repository root:
    python code/19_block_shuffle_and_order_share.py > outputs/block_shuffle_log.txt
Writes outputs/tables/block_shuffle.csv, block_shuffle_per_text.csv and order_share_interval.csv.
"""
import os, sys, argparse, importlib
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import ROOT, MODELS, SEED, load_texts, book_draws, decision_table
shuffle07 = importlib.import_module("07_sentence_order_shuffle")
four_measures, ORDERED = shuffle07.four_measures, shuffle07.ORDERED

BLOCKS = (2, 3)
N_SHUFFLE = 1000
N_BOOT_SHARE = 2000


def block_permutation(T, b, rng):
    """Index of the sentences after the blocks of b consecutive sentences are put in a random order."""
    blocks = [np.arange(i, min(i + b, T)) for i in range(0, T, b)]
    return np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])


def genre_beta(y, flash, logn):
    return np.linalg.lstsq(np.c_[np.ones(len(y)), flash, logn], y, rcond=None)[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--n_shuffle", type=int, default=N_SHUFFLE)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    per_text, summary, share = [], [], []
    if not args.synthetic:
        full = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "sentence_order_shuffle_per_text.csv")).set_index(["encoder", "genre", "pkl_index"])
        order_share = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "order_share.csv")).set_index(["encoder", "measure"])
    for label, _ in MODELS:
        texts = load_texts(label, synthetic=args.synthetic)
        for b in BLOCKS:
            rows = []
            for k, t in enumerate(texts):
                e = t["embs"]
                if e.shape[0] < 2 * b:
                    continue
                obs = four_measures(e)
                rng = np.random.default_rng([SEED, b, k])
                sh = np.array([four_measures(e[block_permutation(e.shape[0], b, rng)]) for _ in range(args.n_shuffle)])
                shm = np.nanmean(sh, axis=0)
                r = {"encoder": label, "block": b, "genre": t["genre"], "is_flash": t["is_flash"], "pkl_index": t["pkl_index"],
                     "book": t["book"], "log_n_sent": t["log_n_sent"]}
                for j, m in enumerate(ORDERED):
                    r[m] = obs[j]; r[m + "_block_free"] = shm[j]; r[m + "_block_order"] = obs[j] - shm[j]
                rows.append(r)
            d = pd.DataFrame(rows).reset_index(drop=True); per_text.append(d)
            draws = book_draws(d)
            tables = {part: decision_table(d, draws, specs=[(m, m + suffix, "log_n_sent") for m in ORDERED]).set_index("measure")
                      for part, suffix in [("observed", ""), ("block_free", "_block_free"), ("block_order", "_block_order")]}
            if not args.synthetic:                    # order component of the full shuffle for the same texts
                f_ = full.loc[list(zip(d.encoder, d.genre, d.pkl_index))]
                assert np.allclose(f_[ORDERED].values, d[ORDERED].values, equal_nan=True, rtol=0, atol=1e-6)
            wil = {}
            for m in ORDERED:
                for g in ["FlashFiction", "ProsePoem"]:
                    x = d[d.genre == g]; ok = np.isfinite(x[m]) & np.isfinite(x[m + "_block_free"])
                    wil[(m, g)] = wilcoxon(x[m][ok], x[m + "_block_free"][ok]).pvalue
            keys = list(wil); adj = dict(zip(keys, multipletests([wil[k] for k in keys], method="fdr_bh")[1]))
            for m in ORDERED:
                s_ = {"encoder": label, "block": b, "measure": m, "n_FF": int((d.is_flash == 1).sum()), "n_PP": int((d.is_flash == 0).sum())}
                for g, gl in [("FlashFiction", "FF"), ("ProsePoem", "PP")]:
                    x = d[d.genre == g]; ok = np.isfinite(x[m]) & np.isfinite(x[m + "_block_free"])
                    s_[f"median_observed_{gl}"] = x[m][ok].median(); s_[f"median_block_free_{gl}"] = x[m + "_block_free"][ok].median()
                    s_[f"wilcoxon_p_BH_{gl}"] = adj[(m, g)]
                s_["differs_from_block_shuffle"] = bool(adj[(m, "FlashFiction")] < 0.05 and adj[(m, "ProsePoem")] < 0.05)
                for part, t_ in tables.items():
                    r = t_.loc[m]
                    for kk in ["cliffs_delta", "book_CI_low", "book_CI_high", "beta", "p_BH", "distinguishable"]:
                        s_[f"{part}_{kk}"] = r[kk]
                assert abs(s_["observed_beta"] - s_["block_free_beta"] - s_["block_order_beta"]) < 1e-9
                if not args.synthetic:
                    y = f_[m + "_order"].values.astype(float); ok = np.isfinite(y)
                    s_["full_order_beta"] = genre_beta(y[ok], d.is_flash.values[ok].astype(float), d.log_n_sent.values[ok])
                summary.append(s_)
            print(label, "block", b, "texts", len(d), flush=True)
        # order share with a book-level interval (full shuffle)
        if args.synthetic:
            pt = d.rename(columns={m + "_block_order": m + "_order" for m in ORDERED})
        else:
            pt = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "sentence_order_shuffle_per_text.csv"))
            pt = pt[pt.encoder == label]
        pt = pt.reset_index(drop=True)
        draws = book_draws(pt, n=N_BOOT_SHARE)
        f, ln = pt.is_flash.values.astype(float), pt.log_n_sent.values
        for m in ["delta", "curvature"]:
            y, yo = pt[m].values.astype(float), pt[m + "_order"].values.astype(float)
            ok = np.isfinite(y) & np.isfinite(yo)
            b_obs, b_ord = genre_beta(y[ok], f[ok], ln[ok]), genre_beta(yo[ok], f[ok], ln[ok])
            if not args.synthetic:
                assert abs(b_ord / b_obs - order_share.loc[(label, m), "order_share_of_beta"]) < 1e-9
            boot = []
            for a, c in draws:
                i = np.concatenate([a, c]); i = i[ok[i]]
                boot.append((genre_beta(y[i], f[i], ln[i]), genre_beta(yo[i], f[i], ln[i])))
            boot = np.array(boot); s = boot[:, 1] / boot[:, 0]
            obs_lo, obs_hi = np.percentile(boot[:, 0], [2.5, 97.5]); ord_lo, ord_hi = np.percentile(boot[:, 1], [2.5, 97.5])
            given = obs_lo > 0 or obs_hi < 0                  # the ratio is given where the interval of its denominator excludes 0
            lo, hi = np.percentile(s, [2.5, 97.5]) if given else (np.nan, np.nan)
            share.append({"encoder": label, "measure": m, "beta_observed": b_obs, "beta_order_component": b_ord,
                          "beta_observed_CI_low": obs_lo, "beta_observed_CI_high": obs_hi,
                          "beta_order_CI_low": ord_lo, "beta_order_CI_high": ord_hi,
                          "order_share": b_ord / b_obs if given else np.nan, "order_share_CI_low": lo, "order_share_CI_high": hi,
                          "resamples_with_opposite_sign_of_beta_observed": float(np.mean(np.sign(boot[:, 0]) != np.sign(b_obs)))})
    pd.concat(per_text).to_csv(os.path.join(args.out, "block_shuffle_per_text.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(args.out, "block_shuffle.csv"), index=False)
    pd.DataFrame(share).to_csv(os.path.join(args.out, "order_share_interval.csv"), index=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
