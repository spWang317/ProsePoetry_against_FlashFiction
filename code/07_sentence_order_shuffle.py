# -*- coding: utf-8 -*-
"""Sentence order: the measures of each text against the same sentences in random order (Supplementary Table S6).

For every text the sentence order is permuted 1,000 times and delta, sigma_S, kappa and Omega are recomputed
(R does not depend on order). Per text: the observed value, the mean over the shuffles (order-free value) and the
order component (observed - shuffle mean). Reported per encoder and measure:
  - whether the measure carries order: Wilcoxon signed-rank test of observed vs shuffle mean within each genre,
    BH over the 8 tests of an encoder (4 measures x 2 genres); "carries order" = adjusted p < 0.05 in both genres;
  - the genre difference of the observed values, of the order-free values and of the order components, each judged
    by the decision rule (book-level CI, book-clustered regression on log(1 + T), BH over the four measures, same sign);
  - whether the order component passes the rule with the sign of the observed difference.
Run from the repository root:
    python code/07_sentence_order_shuffle.py > outputs/sentence_order_shuffle_log.txt
Writes outputs/tables/sentence_order_shuffle.csv and outputs/tables/sentence_order_shuffle_per_text.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from scipy.signal import periodogram
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statsmodels.stats.multitest import multipletests
from analysis_functions import MODELS, SEED, ZERO_STEP, compute_5d_metrics, load_texts, book_draws, decision_table

ORDERED = ["delta", "surprisal_std", "curvature", "spec_centroid"]
N_SHUFFLE = 1000


def four_measures(e):
    """delta, sigma_S, kappa, Omega exactly as compute_5d_metrics, without R."""
    T = e.shape[0]
    delta = np.linalg.norm(e[-1] - e[0])
    c = np.clip(np.sum(e[:-1] * e[1:], axis=1), -1.0, 1.0)
    sigma = np.std(-np.log((c + 1.0) / 2.0 + 1e-12))
    steps = e[1:] - e[:-1]
    n = np.linalg.norm(steps, axis=1)
    ok = (n[:-1] > ZERO_STEP) & (n[1:] > ZERO_STEP)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = np.sum(steps[:-1] * steps[1:], axis=1) / (n[:-1] * n[1:])
    ang = np.arccos(np.clip(cosang[ok], -1.0, 1.0))
    kappa = ang.mean() if len(ang) >= 2 else np.nan
    x = n - n.mean()
    f, psd = periodogram(x, fs=1.0, nfft=64)
    pos = f > 0
    tot = psd[pos].sum()
    omega = (f[pos] * psd[pos]).sum() / tot if tot > 1e-12 else 0.0
    return np.array([delta, sigma, kappa, omega])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--n_shuffle", type=int, default=N_SHUFFLE)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    per_text, summary = [], []
    for label, _ in MODELS:
        texts = load_texts(label, synthetic=args.synthetic)
        rows = []
        for k, t in enumerate(texts):
            e = t["embs"]
            obs = four_measures(e)
            ref = compute_5d_metrics(e)
            # observed and shuffled values both come from four_measures (vectorised); in float32 its curvature differs from
            # the loop of compute_5d_metrics by rounding near arccos(+-1), at most 2.5e-5 in the sample
            assert np.allclose(obs, [ref[m] for m in ORDERED], equal_nan=True, rtol=0, atol=1e-4)
            rng = np.random.default_rng([SEED, k])           # one stream per text, reproducible
            sh = np.array([four_measures(e[rng.permutation(e.shape[0])]) for _ in range(args.n_shuffle)])
            shm = np.nanmean(sh, axis=0)
            r = {"encoder": label, "genre": t["genre"], "is_flash": t["is_flash"], "pkl_index": t["pkl_index"],
                 "book": t["book"], "log_n_sent": t["log_n_sent"]}
            for j, m in enumerate(ORDERED):
                r[m] = obs[j]; r[m + "_shuffled"] = shm[j]; r[m + "_order"] = obs[j] - shm[j]
                r[m + "_shuffled_sd"] = np.nanstd(sh[:, j])
            rows.append(r)
        d = pd.DataFrame(rows).reset_index(drop=True)
        per_text.append(d)
        draws = book_draws(d)
        tables = {part: decision_table(d, draws, specs=[(m, m + suffix, "log_n_sent") for m in ORDERED]).set_index("measure")
                  for part, suffix in [("observed", ""), ("order_free", "_shuffled"), ("order_component", "_order")]}
        wil = {}
        for m in ORDERED:
            for g, gl in [("FlashFiction", "FF"), ("ProsePoem", "PP")]:
                x = d[d.genre == g]; ok = np.isfinite(x[m]) & np.isfinite(x[m + "_shuffled"])
                wil[(m, gl)] = wilcoxon(x[m][ok], x[m + "_shuffled"][ok]).pvalue
        keys = list(wil); adj = dict(zip(keys, multipletests([wil[k] for k in keys], method="fdr_bh")[1]))
        for m in ORDERED:
            s_ = {"encoder": label, "measure": m}
            for g, gl in [("FlashFiction", "FF"), ("ProsePoem", "PP")]:
                x = d[d.genre == g]; ok = np.isfinite(x[m]) & np.isfinite(x[m + "_shuffled"])
                s_[f"median_observed_{gl}"] = x[m][ok].median(); s_[f"median_shuffled_{gl}"] = x[m + "_shuffled"][ok].median()
                s_[f"wilcoxon_p_{gl}"] = wil[(m, gl)]; s_[f"wilcoxon_p_BH_{gl}"] = adj[(m, gl)]
            s_["carries_order"] = bool(adj[(m, "FF")] < 0.05 and adj[(m, "PP")] < 0.05)
            for part, t in tables.items():
                r = t.loc[m]
                for k in ["cliffs_delta", "book_CI_low", "book_CI_high", "beta", "p", "p_BH", "distinguishable", "borderline"]:
                    s_[f"{part}_{k}"] = r[k]
            s_["order_component_passes_with_observed_sign"] = bool(
                s_["order_component_distinguishable"]
                and np.sign(s_["order_component_cliffs_delta"]) == np.sign(s_["observed_cliffs_delta"]))
            summary.append(s_)
            print(f"{label:24s} {m:16s} carries order {s_['carries_order']} | Δ order-free {s_['order_free_cliffs_delta']:+.3f} "
                  f"({'pass' if s_['order_free_distinguishable'] else 'no'}) | Δ order {s_['order_component_cliffs_delta']:+.3f} "
                  f"({'pass' if s_['order_component_distinguishable'] else 'no'}) | "
                  f"order component passes with the observed sign {s_['order_component_passes_with_observed_sign']}")
    pd.concat(per_text).to_csv(os.path.join(args.out, "sentence_order_shuffle_per_text.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(args.out, "sentence_order_shuffle.csv"), index=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
