# -*- coding: utf-8 -*-
"""Classification from length and the five measures together, against length alone.

Folds, classifiers and length input as in 09_grouped_classification.py (stratified group 10-fold cross-validation
with books kept together, repeated with seeds 0-9; random forest and logistic regression). Inputs: length
(trajectory sentence count, trajectory words per sentence), and length together with the five measures of each
encoder. Paired difference in AUROC (length and measures - length, same classifier, same fold): mean over the 100
folds with the Nadeau-Bengio corrected repeated cross-validation t interval.

Run from the repository root:
    python code/20_joint_classification.py > outputs/joint_classification_log.txt
Writes outputs/tables/joint_classification_folds.csv, joint_classification_summary.csv and
classification_length_and_measures_vs_length.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import ROOT, MODELS, MEASURES, REPEATS, K, CLASSIFIERS, scores, nadeau_bengio, load_texts, measures_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames = {label: measures_frame(load_texts(label, synthetic=args.synthetic), label, check=not args.synthetic)
              .sort_values(["genre", "pkl_index"]).reset_index(drop=True) for label, _ in MODELS}
    base = frames[MODELS[0][0]]
    for label, _ in MODELS[1:]:
        assert (frames[label][["genre", "pkl_index"]].values == base[["genre", "pkl_index"]].values).all()
    y = base.is_flash.values; groups = pd.factorize(base.book)[0]
    length = base[["T", "wps_traj"]].values.astype(float)
    inputs = {("length", "-"): length}
    for label, _ in MODELS:
        inputs[("length and five measures", label)] = np.c_[length, frames[label][MEASURES].values.astype(float)]
    rows, ratios = [], []
    for r in range(REPEATS):
        for f, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=r).split(base, y, groups)):
            ratios.append(len(te) / len(tr))
            for (feat, enc), X in inputs.items():
                for cname, make in CLASSIFIERS.items():
                    rows.append({"repeat": r, "fold": f, "features": feat, "encoder": enc, "classifier": cname, **scores(make(), X, y, tr, te)})
    folds = pd.DataFrame(rows)
    if not args.synthetic:      # the length rows are those of 09_grouped_classification.py
        ref = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "classification_folds.csv"))
        a = folds[folds.features == "length"].sort_values(["classifier", "repeat", "fold"]).AUROC.values
        b = ref[ref.features == "length"].sort_values(["classifier", "repeat", "fold"]).AUROC.values
        assert np.allclose(a, b, atol=1e-12), "length rows differ from classification_folds.csv"
    folds.to_csv(os.path.join(args.out, "joint_classification_folds.csv"), index=False)
    s = folds.groupby(["features", "encoder", "classifier"])[["accuracy", "F1", "AUROC"]].agg(["mean", "std"]).reset_index()
    s.columns = ["_".join(c).strip("_") for c in s.columns]
    s.to_csv(os.path.join(args.out, "joint_classification_summary.csv"), index=False)
    ratio = float(np.mean(ratios)); kr = REPEATS * K
    paired = []
    for label, _ in MODELS:
        for cname in CLASSIFIERS:
            a = folds[(folds.features == "length and five measures") & (folds.encoder == label) & (folds.classifier == cname)].sort_values(["repeat", "fold"]).AUROC.values
            b = folds[(folds.features == "length") & (folds.classifier == cname)].sort_values(["repeat", "fold"]).AUROC.values
            m, lo, hi, p = nadeau_bengio(a - b, ratio, kr)
            paired.append({"encoder": label, "classifier": cname, "mean_AUROC_difference": m, "CI_low": lo, "CI_high": hi, "p": p,
                           "folds_positive": int((a - b > 0).sum()), "folds": kr, "test_train_ratio": ratio,
                           "category": "higher than length" if lo > 0 else ("lower than length" if hi < 0 else "interval includes 0")})
            print(paired[-1], flush=True)
    pd.DataFrame(paired).to_csv(os.path.join(args.out, "classification_length_and_measures_vs_length.csv"), index=False)
    cats = [x["category"] for x in paired]
    print("all six intervals above 0:", all(c == "higher than length" for c in cats), "|", {c: cats.count(c) for c in sorted(set(cats))})
    print("written", args.out)


if __name__ == "__main__":
    main()
