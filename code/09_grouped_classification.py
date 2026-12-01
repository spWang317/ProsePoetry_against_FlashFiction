# -*- coding: utf-8 -*-
"""Classification of single texts with folds grouped by book (Table 4, Supplementary Table S12a).

Stratified group 10-fold cross-validation (books never split across folds), repeated with seeds 0-9.
Inputs: majority class, length (trajectory sentence count, trajectory words per sentence), the five measures of each
encoder; random forest (300 trees, balanced class weights, seed 42) and logistic regression (standardised inputs,
at most 5,000 iterations). Paired difference in AUROC (five measures - length, same classifier, same fold): mean over
the 100 folds with the Nadeau-Bengio corrected repeated cross-validation t interval.
The six comparisons (3 encoders x 2 classifiers) are summarised in one line: if all six fall in the same category
("slightly better than length" / "about as well as length" / "worse than length"), that category; otherwise
"not clearly different from length alone (k of six comparisons slightly better, m worse)".
Run from the repository root:
    python code/09_grouped_classification.py > outputs/grouped_classification_log.txt
Writes outputs/tables/classification_folds.csv, classification_summary.csv,
classification_five_measures_vs_length.csv and classification_five_measures_vs_length.txt.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import (MODELS, MEASURES, REPEATS, K, CLASSIFIERS, scores, nadeau_bengio, load_texts,
                                measures_frame)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fold_rows = []
    frames = {label: measures_frame(load_texts(label, synthetic=args.synthetic), label, check=not args.synthetic)
              .sort_values(["genre", "pkl_index"]).reset_index(drop=True) for label, _ in MODELS}
    base = frames[MODELS[0][0]]
    for label, _ in MODELS[1:]:     # the same texts in the same order under every encoder
        assert (frames[label][["genre", "pkl_index"]].values == base[["genre", "pkl_index"]].values).all()
    y = base.is_flash.values; groups = pd.factorize(base.book)[0]
    inputs = {("length", "-"): base[["T", "wps_traj"]].values.astype(float)}
    for label, _ in MODELS:
        inputs[("five measures", label)] = frames[label][MEASURES].values.astype(float)
    ratios = []
    for r in range(REPEATS):
        for f, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=r).split(base, y, groups)):
            ratios.append(len(te) / len(tr))
            maj = int(np.mean(y[tr]) >= 0.5)
            fold_rows.append({"repeat": r, "fold": f, "features": "majority class", "encoder": "-", "classifier": "-",
                              "accuracy": accuracy_score(y[te], np.full(len(te), maj)), "F1": np.nan, "AUROC": 0.5})
            for (feat, enc), X in inputs.items():
                for cname, make in CLASSIFIERS.items():
                    fold_rows.append({"repeat": r, "fold": f, "features": feat, "encoder": enc, "classifier": cname,
                                      **scores(make(), X, y, tr, te)})
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(os.path.join(args.out, "classification_folds.csv"), index=False)
    summ = folds.groupby(["features", "encoder", "classifier"])[["accuracy", "F1", "AUROC"]].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(c).strip("_") for c in summ.columns]
    summ.to_csv(os.path.join(args.out, "classification_summary.csv"), index=False)
    ratio = float(np.mean(ratios)); kr = REPEATS * K
    paired = []
    for label, _ in MODELS:
        for cname in CLASSIFIERS:
            a = folds[(folds.features == "five measures") & (folds.encoder == label) & (folds.classifier == cname)].sort_values(["repeat", "fold"]).AUROC.values
            b = folds[(folds.features == "length") & (folds.classifier == cname)].sort_values(["repeat", "fold"]).AUROC.values
            m, lo, hi, p = nadeau_bengio(a - b, ratio, kr)
            paired.append({"encoder": label, "classifier": cname, "mean_AUROC_difference": m, "CI_low": lo, "CI_high": hi,
                           "p": p, "folds_positive": int((a - b > 0).sum()), "folds": kr, "test_train_ratio": ratio,
                           "category": "slightly better than length" if lo > 0 else ("worse than length" if hi < 0 else "about as well as length")})
            print(paired[-1])
    pdf = pd.DataFrame(paired)
    pdf.to_csv(os.path.join(args.out, "classification_five_measures_vs_length.csv"), index=False)
    cats = pdf.category.tolist()
    if len(set(cats)) == 1:
        sentence = cats[0]
    else:
        sentence = (f"not clearly different from length alone ({cats.count('slightly better than length')} of six comparisons "
                    f"slightly better, {cats.count('worse than length')} worse)")
    open(os.path.join(args.out, "classification_five_measures_vs_length.txt"), "w").write(sentence + "\n")
    print("summary of the six comparisons:", sentence)
    print("written", args.out)


if __name__ == "__main__":
    main()
