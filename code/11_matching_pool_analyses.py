# -*- coding: utf-8 -*-
"""Analyses on the measures of every text eligible for matching, and the classification baselines
(Table 4, Supplementary Tables S8c-e, S9d-f, S10e-f, S12b-c).

Inputs: data/matching_pool/{pool_measures.csv, text_features.csv, tfidf_grouped.json}, written by
requires_source_texts/pool_measures_and_baselines.py; data/corpus_table.csv; data/sample_rows.csv.
  Source-text split      decision rule on the analysis sample measured on the sentences of the source-text split
                         (matched length = measured length).
  Mean-centred, whitened decision rule on the analysis sample with mean-centred and with whitened vectors
                         (trajectory split).
  Repeated draws         1,000 random draws of the matching (source-text length grid, seeds 1-1000; seed 42 must
                         reproduce the analysis sample).
  Trajectory matching    1,000 draws of a matching on trajectory length (same grid widths), and the decision rule on
                         its seed-42 draw.
  Grid widths            the 8 other grid widths (sentences 1, 2, 3 x words per sentence 1.0, 1.5, 2.0), 200 draws each.
      Per draw and measure: Cliff's delta, the BH-adjusted book-clustered regression p and whether delta and beta share
      a sign. Reported: median and 2.5-97.5% of delta, share of draws with the sign of the analysis sample, share of
      draws passing (p_BH < .05 with delta and beta of the same sign; no bootstrap per draw), and the mean overlap of
      the drawn texts with the analysis sample per genre.
  Sample and pool        the analysis sample against the rest of the pool (medians per genre).
  Surface features       classification from surface features with the grouped folds of 09_grouped_classification.py,
                         alone and with length; paired AUROC difference five measures - surface features (Nadeau-Bengio).
  Word TF-IDF            classification from word TF-IDF with grouped folds: summary; its folds must equal those of
                         09_grouped_classification.py.
Run from the repository root:
    python code/11_matching_pool_analyses.py > outputs/matching_pool_analyses_log.txt
Writes outputs/tables/pool_genre_differences.csv, repeated_matching.csv, baseline_classification_folds.csv,
baseline_classification_summary.csv and classification_five_measures_vs_baselines.csv.
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import (ROOT, MODELS, MEASURES, REPEATS, K, CLASSIFIERS, scores, nadeau_bengio, cliffs_delta,
                                book_draws, decision_table, cluster_ols, stratified_match)

SURFACE = ["dialogue_share", "sentence_length_sd", "full_stops_per_100_words", "commas_per_100_words",
           "question_marks_per_100_words", "exclamation_marks_per_100_words", "ellipses_per_100_words",
           "quotation_marks_per_100_words"]


def frame(pm, corpus, encoder, split, version, only_sample):
    d = pm[(pm.encoder == encoder) & (pm.split == split) & (pm.version == version)]
    if only_sample:
        d = d[d.in_sample]
    d = d.merge(corpus, on=["genre", "row"], how="left")
    d["is_flash"] = (d.genre == "FlashFiction").astype(int)
    d["book"] = d.genre + "|" + d.book_title
    d["T"] = d.n_sentences
    d["log_n_sent"] = np.log1p(d["T"])
    return d.reset_index(drop=True)


def draw_stats(d):
    """Cliff's delta, BH-adjusted book-clustered p and sign agreement of the five measures in one drawn sample."""
    out, ps = {}, []
    for m in MEASURES:
        ok = np.isfinite(d[m])
        out[m] = cliffs_delta(d[m][ok & (d.is_flash == 1)], d[m][ok & (d.is_flash == 0)])
        b, _, _, p = cluster_ols(d, m)
        ps.append(p); out[m + "_same_sign"] = bool(np.sign(b) == np.sign(out[m]))
    for m, q in zip(MEASURES, multipletests(ps, method="fdr_bh")[1]):
        out[m + "_pBH"] = q
    return out


def repeated(pool_by_genre, meas, s_col, d_col, s_step, d_step, seeds, sample_rows):
    rows = []
    for sd in seeds:
        m = stratified_match(pool_by_genre["FlashFiction"], pool_by_genre["ProsePoem"], seed=sd,
                             s_col=s_col, d_col=d_col, s_step=s_step, d_step=d_step)
        d = m[["genre", "row"]].merge(meas, on=["genre", "row"]).reset_index(drop=True)
        ov = {f"overlap_{g}": float(np.mean([(g, r) in sample_rows for r in m.row[m.genre == g]])) for g in ["FlashFiction", "ProsePoem"]}
        rows.append({"seed": sd, "n": len(d), **ov, **draw_stats(d)})
    return pd.DataFrame(rows)


def summarise(draws, ref_sign, label, what):
    rows = []
    for m in MEASURES:
        x = draws[m]
        rows.append({"encoder": label, "draws": what, "measure": m, "n_draws": len(x), "median_delta": x.median(),
                     "delta_2.5": x.quantile(.025), "delta_97.5": x.quantile(.975),
                     "share_same_sign_as_sample": float((np.sign(x) == ref_sign[m]).mean()),
                     "share_passing": float(((draws[m + "_pBH"] < .05) & draws[m + "_same_sign"]).mean()),
                     "mean_overlap_FF": draws.overlap_FlashFiction.mean(), "mean_overlap_PP": draws.overlap_ProsePoem.mean()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/matching_pool")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--n_draws", type=int, default=1000)
    ap.add_argument("--n_draws_width", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pm = pd.read_csv(os.path.join(args.pool, "pool_measures.csv"))
    corpus = pd.read_csv(os.path.join(ROOT, "data", "corpus_table.csv"), low_memory=False)
    meta = corpus[["genre", "row", "book_title", "author", "n_sent_source", "wps_source", "n_sent_traj", "wps_traj"]]
    sample = pd.read_csv(os.path.join(ROOT, "data", "sample_rows.csv"))
    prim, summ = [], []

    # decision rule on the analysis sample: source-text split, mean-centred and whitened vectors
    for label, _ in MODELS:
        for split, version, name in [("source", "as_embedded", "source-text split"),
                                     ("trajectory", "mean_centred", "mean-centred"),
                                     ("trajectory", "whitened", "whitened")]:
            d = frame(pm, meta, label, split, version, only_sample=True)
            assert len(d) == 758
            t = decision_table(d, book_draws(d)); t.insert(0, "variant", name); t.insert(1, "encoder", label)
            prim.append(t); print(label, name, "distinguishable:", list(t.measure[t.distinguishable]))

    # pool in corpus-table order, as in 01_length_matching.py
    pool = {}
    for g in ["FlashFiction", "ProsePoem"]:
        c = corpus[corpus.genre == g].reset_index(drop=True)
        pool[g] = c[(c.n_sent_source >= 5) & (c.n_sent_traj >= 5)].copy()
    m42 = stratified_match(pool["FlashFiction"], pool["ProsePoem"], seed=42, s_col="n_sent_source", d_col="wps_source")
    got = set(zip(m42.genre, m42.row)); want = set(zip(sample.genre, sample.row))
    sample_rows = want
    assert got == want, "seed 42 does not reproduce the analysis sample"
    seeds = list(range(1, args.n_draws + 1))
    for label, _ in MODELS:
        meas = frame(pm, meta, label, "trajectory", "as_embedded", only_sample=False)
        ref = frame(pm, meta, label, "trajectory", "as_embedded", only_sample=True)
        ref_sign = {m: np.sign(cliffs_delta(ref[m][ref.is_flash == 1].dropna(), ref[m][ref.is_flash == 0].dropna())) for m in MEASURES}
        by_source = repeated(pool, meas, "n_sent_source", "wps_source", 2, 1.5, seeds, sample_rows)
        summ += summarise(by_source, ref_sign, label, "source-length grid 2 x 1.5")
        by_traj = repeated(pool, meas, "n_sent_traj", "wps_traj", 2, 1.5, seeds, sample_rows)
        summ += summarise(by_traj, ref_sign, label, "trajectory-length grid 2 x 1.5")
        m42t = stratified_match(pool["FlashFiction"], pool["ProsePoem"], seed=42, s_col="n_sent_traj", d_col="wps_traj")
        d = m42t[["genre", "row"]].merge(meas, on=["genre", "row"]).reset_index(drop=True)
        t = decision_table(d, book_draws(d)); t.insert(0, "variant", "trajectory-length matching, seed 42"); t.insert(1, "encoder", label)
        prim.append(t)
        for s_step in (1, 2, 3):
            for d_step in (1.0, 1.5, 2.0):
                if (s_step, d_step) == (2, 1.5):
                    continue
                w = repeated(pool, meas, "n_sent_source", "wps_source", s_step, d_step, list(range(1, args.n_draws_width + 1)), sample_rows)
                summ += summarise(w, ref_sign, label, f"source-length grid {s_step} x {d_step}")
        # the sample against the rest of the pool
        for g in ["FlashFiction", "ProsePoem"]:
            x = meas[meas.genre == g]
            for m in MEASURES:
                summ.append({"encoder": label, "draws": f"pool comparison {g}", "measure": m,
                             "median_sample": x[m][x.in_sample].median(), "median_rest_of_pool": x[m][~x.in_sample].median(),
                             "n_sample": int(x.in_sample.sum()), "n_rest": int((~x.in_sample).sum())})
        print(label, "draws done", flush=True)
    pd.concat(prim).to_csv(os.path.join(args.out, "pool_genre_differences.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(args.out, "repeated_matching.csv"), index=False)

    # surface features and word TF-IDF with the grouped folds
    feats = pd.read_csv(os.path.join(args.pool, "text_features.csv"))
    base = frame(pm, meta, MODELS[0][0], "trajectory", "as_embedded", only_sample=True).sort_values(["genre", "sample_index"]).reset_index(drop=True)
    base = base.merge(feats, on=["genre", "row"], how="left")
    y = base.is_flash.values; groups = pd.factorize(base.book)[0]
    X = {"surface features": base[SURFACE].values, "surface features + length": np.c_[base[SURFACE].values, base[["n_sent_traj", "wps_traj"]].values]}
    five = {label: frame(pm, meta, label, "trajectory", "as_embedded", only_sample=True).sort_values(["genre", "sample_index"]).reset_index(drop=True)[MEASURES].values for label, _ in MODELS}
    tf = json.load(open(os.path.join(args.pool, "tfidf_grouped.json")))["folds"]
    rows, ratios = [], []
    for r in range(REPEATS):
        for f, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=r).split(base, y, groups)):
            ratios.append(len(te) / len(tr))
            ids = sorted(f"{g}:{i}" for g, i in zip(base.genre.values[te], base.sample_index.values[te]))
            recs = [x for x in tf if x["repeat"] == r and x["fold"] == f]
            assert sorted(x["classifier"] for x in recs) == sorted(CLASSIFIERS), f"TF-IDF records missing for repeat {r} fold {f}"
            for rec in recs:
                assert sorted(rec["test_texts"]) == ids, "TF-IDF folds differ from the folds computed here"
                rows.append({"repeat": r, "fold": f, "features": "word TF-IDF", "encoder": "-", "classifier": rec["classifier"],
                             "accuracy": rec["accuracy"], "F1": rec["F1"], "AUROC": rec["AUROC"]})
            for name, M in X.items():
                for cname, make in CLASSIFIERS.items():
                    rows.append({"repeat": r, "fold": f, "features": name, "encoder": "-", "classifier": cname, **scores(make(), M, y, tr, te)})
            for lab, M in five.items():
                for cname, make in CLASSIFIERS.items():
                    rows.append({"repeat": r, "fold": f, "features": "five measures", "encoder": lab, "classifier": cname, **scores(make(), M, y, tr, te)})
    folds = pd.DataFrame(rows)
    folds.to_csv(os.path.join(args.out, "baseline_classification_folds.csv"), index=False)
    s = folds.groupby(["features", "encoder", "classifier"])[["accuracy", "F1", "AUROC"]].agg(["mean", "std"]).reset_index()
    s.columns = ["_".join(c).strip("_") for c in s.columns]
    s.to_csv(os.path.join(args.out, "baseline_classification_summary.csv"), index=False)
    paired = []
    for lab in five:
        for cname in CLASSIFIERS:
            a = folds[(folds.features == "five measures") & (folds.encoder == lab) & (folds.classifier == cname)].sort_values(["repeat", "fold"]).AUROC.values
            for other in ["surface features", "word TF-IDF"]:
                b = folds[(folds.features == other) & (folds.classifier == cname)].sort_values(["repeat", "fold"]).AUROC.values
                m, lo, hi, p = nadeau_bengio(a - b, float(np.mean(ratios)), REPEATS * K)
                paired.append({"encoder": lab, "classifier": cname, "compared_with": other, "mean_AUROC_difference": m,
                               "CI_low": lo, "CI_high": hi, "p": p})
    pd.DataFrame(paired).to_csv(os.path.join(args.out, "classification_five_measures_vs_baselines.csv"), index=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
