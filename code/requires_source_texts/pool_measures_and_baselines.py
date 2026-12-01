# -*- coding: utf-8 -*-
"""The five measures of every text eligible for matching, surface features, and the word TF-IDF classifiers with
folds grouped by book (input of 11_matching_pool_analyses.py).

Needs the two source files (CSV with the full texts). They are under copyright and are not included.

    python code/requires_source_texts/pool_measures_and_baselines.py --ff_csv <flash fiction> --pp_csv <prose poems> \
        --corpus_table data/corpus_table.csv --sample data/sample_rows.csv --reference_measures outputs/statistics \
        --word_baseline data/embeddings/word_baseline.json --out data/matching_pool

Pool: the 6,237 texts with at least five sentences under both splits (corpus_table.csv).
1. Both splits are recomputed and must give the sentence counts and words per sentence of corpus_table.csv.
2. Surface features from the raw text: share of characters inside paired quotation marks (“…”, "…", 「…」, 『…』,
   ‘…’; an unpaired mark opens no dialogue), SD of words per sentence (source-text split), and per 100 words the counts
   of . , ? ! ellipses (… and ...) and quotation marks. The number of texts with unbalanced quotation marks is recorded.
3. For each encoder and split (trajectory, source text) every sentence is embedded (unit length) and the five
   measures are computed for three versions of the vectors: as embedded; mean-centred (the encoder's mean over all
   sentences of the pool in that split subtracted, then unit length); whitened (centred and multiplied by
   Sigma^(-1/2) estimated on the same sentences, eigenvalues floored at 1e-5 of their mean, then unit length).
   Check: the trajectory measures of the 758 sampled texts as embedded equal the values in outputs/statistics/
   (|diff| < 1e-4 and the same NaN positions; per-measure differences recorded; the sentences are batched differently
   from embed_sample.py, so the vectors differ by floating-point noise).
4. Word TF-IDF classifiers on the analysis sample (trajectory sentences joined), random forest and logistic
   regression as in Table 4, with stratified group 10-fold CV grouped by book, repeated with seeds 0-9.
   Check: the ungrouped stratified 10-fold logistic-regression fold scores equal word_baseline.json (1e-9).
Outputs in --out (no text): pool_measures.csv, text_features.csv, tfidf_grouped.json, run_info.json.
Exits with status 1 if a check fails (the files are still written for inspection).
"""
import os, sys, re, json, time, hashlib, argparse, platform
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # code/
from segment_corpus import segment_texts, words_per_sentence, TEXT_COL
from measures_and_statistics import compute_5d_metrics

ENCODERS = [  # file tag, model, revision, sentence prefix, label in the output files
    ("ko-sroberta-multitask", "jhgan/ko-sroberta-multitask", "8fca7c9c98c26599be0e14b9916b11a756a26f19", "", "ko-sroberta-multitask"),
    ("bge-m3", "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "", "bge-m3"),
    ("me5-large", "intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", "query: ", "multilingual-e5-large"),
]
MAX_TOKENS = 512
MEASURES = ["delta", "surprisal_std", "global_resonance", "curvature", "spec_centroid"]
QUOTED = re.compile(r'“[^”]*”|"[^"]*"|「[^」]*」|『[^』]*』|‘[^’]*’')
QUOTE_MARKS = "“”\"「」『』‘’'"


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def surface_features(raw, source_sents):
    raw = str(raw)
    chars = len(re.sub(r"\s", "", raw))
    inside = sum(len(re.sub(r"\s", "", m.group(0))) - 2 for m in QUOTED.finditer(raw))
    words = max(len(raw.split()), 1)
    wps = [len(s.split()) for s in source_sents]
    per100 = lambda n: 100.0 * n / words
    return {"dialogue_share": inside / chars if chars else 0.0,
            "sentence_length_sd": float(np.std(wps)) if wps else 0.0,
            "full_stops_per_100_words": per100(raw.count(".") - 3 * raw.count("...")),
            "commas_per_100_words": per100(raw.count(",")),
            "question_marks_per_100_words": per100(raw.count("?")),
            "exclamation_marks_per_100_words": per100(raw.count("!")),
            "ellipses_per_100_words": per100(raw.count("…") + raw.count("...")),
            "quotation_marks_per_100_words": per100(sum(raw.count(q) for q in QUOTE_MARKS))}


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff_csv", required=True); ap.add_argument("--pp_csv", required=True)
    ap.add_argument("--corpus_table", required=True); ap.add_argument("--sample", required=True)
    ap.add_argument("--reference_measures", required=True, help="folder with <encoder>/Pure_Metrics_Data_Final_5D.csv")
    ap.add_argument("--word_baseline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--kss_backend", default="auto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    failures, info = [], {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version()}

    corpus = pd.read_csv(args.corpus_table, low_memory=False)
    pool = corpus[(corpus.n_sent_source >= 5) & (corpus.n_sent_traj >= 5)].sort_values(["genre", "row"]).reset_index(drop=True)
    print("pool:", pool.groupby("genre").size().to_dict(), flush=True)
    raw = {"FlashFiction": pd.read_csv(args.ff_csv, low_memory=False), "ProsePoem": pd.read_csv(args.pp_csv, low_memory=False)}

    # 1. segmentation, checked against corpus_table.csv
    segs = {}
    for genre in ["FlashFiction", "ProsePoem"]:
        p = pool[pool.genre == genre]
        texts = raw[genre].loc[p.row.values, TEXT_COL[genre]].fillna("").tolist()
        out = segment_texts(texts, args.workers, args.kss_backend, genre)
        for r, s, t in zip(p.itertuples(), out, texts):
            if (len(s["traj"]), len(s["source"])) != (r.n_sent_traj, r.n_sent_source) or \
               abs(words_per_sentence(s["traj"]) - r.wps_traj) > 1e-9 or abs(words_per_sentence(s["source"]) - r.wps_source) > 1e-9:
                failures.append(f"segmentation differs from corpus_table: {genre} row {r.row}")
            segs[(genre, int(r.row))] = (s["traj"], s["source"], t)
    print("segmentation checked:", "OK" if not failures else f"{len(failures)} texts differ", flush=True)

    # 2. surface features
    feats = pd.DataFrame([{"genre": g, "row": r, **surface_features(t, src)} for (g, r), (_, src, t) in segs.items()])
    def unbalanced(t):
        t = str(t)
        return any(t.count(a) != t.count(b) for a, b in [("“", "”"), ("「", "」"), ("『", "』"), ("‘", "’")]) or t.count('"') % 2 == 1
    info["texts_with_unbalanced_quotes"] = {g: int(sum(unbalanced(t) for (gg, _), (_, _, t) in segs.items() if gg == g))
                                            for g in ["FlashFiction", "ProsePoem"]}
    feats.to_csv(os.path.join(args.out, "text_features.csv"), index=False)

    # 3. embeddings and measures
    import torch, sklearn, sentence_transformers
    from sentence_transformers import SentenceTransformer
    info.update({"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
                 "scikit-learn": sklearn.__version__, "numpy": np.__version__})
    keys = list(segs.keys())
    sample = pd.read_csv(args.sample)
    in_sample = {(g, int(r)): int(i) for g, r, i in zip(sample.genre, sample.row, sample.sample_index)}
    rows = []
    for tag, name, revision, prefix, label in ENCODERS:
        model = SentenceTransformer(name, device=args.device, revision=revision)
        if tag != "ko-sroberta-multitask":
            model.max_seq_length = min(int(model.max_seq_length or MAX_TOKENS), MAX_TOKENS)
        for split, j in [("trajectory", 0), ("source", 1)]:
            lists = [segs[k][j] for k in keys]
            flat = [prefix + s for sl in lists for s in sl]
            t0 = time.time()
            V = model.encode(flat, normalize_embeddings=True, batch_size=args.batch_size, show_progress_bar=False).astype(np.float64)
            print(f"  [{tag} {split}] {len(flat)} sentences ({(time.time() - t0) / 60:.1f} min)", flush=True)
            mu = V.mean(axis=0)
            C = np.cov(V - mu, rowvar=False)
            w, U = np.linalg.eigh(C)
            w = np.maximum(w, 1e-5 * w.mean())
            W = (U / np.sqrt(w)) @ U.T
            versions = {"as_embedded": V, "mean_centred": unit(V - mu), "whitened": unit((V - mu) @ W)}
            starts = np.cumsum([0] + [len(sl) for sl in lists])
            for vname, X in versions.items():
                for i, k in enumerate(keys):
                    m = compute_5d_metrics(X[starts[i]:starts[i + 1]])
                    rows.append({"genre": k[0], "row": k[1], "encoder": label, "split": split, "version": vname,
                                 "in_sample": k in in_sample, "sample_index": in_sample.get(k, -1),
                                 "n_sentences": starts[i + 1] - starts[i], **{q: m[q] for q in MEASURES}})
            del V, versions
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    pm = pd.DataFrame(rows)
    pm.to_csv(os.path.join(args.out, "pool_measures.csv"), index=False)
    # check: the measures of the sample in outputs/statistics/
    checks = {}
    for _, _, _, _, label in ENCODERS:
        ref = pd.read_csv(os.path.join(args.reference_measures, label, "Pure_Metrics_Data_Final_5D.csv"))
        mine = pm[(pm.encoder == label) & (pm.split == "trajectory") & (pm.version == "as_embedded") & pm.in_sample]
        j = mine.merge(ref, left_on=["genre", "sample_index"], right_on=["genre", "pkl_index"], suffixes=("", "_ref"))
        per = {q: float(np.nanmax(np.abs(j[q] - j[q + "_ref"]))) for q in MEASURES} if len(j) == 758 else {}
        nan_same = bool(len(j) == 758 and all((j[q].isna() == j[q + "_ref"].isna()).all() for q in MEASURES))
        diff = max(per.values()) if per else float("nan")
        checks[label] = {"n": int(len(j)), "max_abs_difference": diff, "per_measure": per, "nan_positions_equal": nan_same}
        if not (len(j) == 758 and diff < 1e-4 and nan_same):
            failures.append(f"measures of the sample not reproduced for {label}: {checks[label]}")
    info["check_released_measures"] = checks
    print("measures of the sample:", checks, flush=True)

    # 4. word TF-IDF, grouped by book
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
    s = sample.merge(corpus[["genre", "row", "book_title"]], on=["genre", "row"]).sort_values(["genre", "sample_index"]).reset_index(drop=True)
    docs = np.array([" ".join(segs[(g, int(r))][0]) for g, r in zip(s.genre, s.row)], dtype=object)
    y = (s.genre == "FlashFiction").astype(int).values
    groups = pd.factorize(s.genre + "|" + s.book_title)[0]
    vec = lambda: TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\S+", min_df=2, sublinear_tf=True)
    clfs = {"random forest": lambda: RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced"),
            "logistic regression": lambda: LogisticRegression(max_iter=5000)}
    # check against the baseline with folds of texts written by embed_sample.py (same documents in the order prose poetry, flash fiction)
    order = np.r_[np.where(y == 0)[0], np.where(y == 1)[0]]
    ref = json.load(open(args.word_baseline))
    cv = cross_validate(make_pipeline(vec(), clfs["logistic regression"]()), docs[order], y[order],
                        cv=StratifiedKFold(10, shuffle=True, random_state=42), scoring=["roc_auc"], error_score="raise")
    dmax = float(np.max(np.abs(np.array(cv["test_roc_auc"]) - np.array(ref["logistic_regression"]["roc_auc"]["folds"]))))
    info["check_word_baseline_max_abs_fold_difference"] = dmax
    if not dmax < 1e-9:
        failures.append(f"word baseline not reproduced: {dmax}")
    folds = []
    for r in range(10):
        for f, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=r).split(docs, y, groups)):
            for cname, make in clfs.items():
                pipe = make_pipeline(vec(), make()).fit(docs[tr], y[tr])
                p = pipe.predict_proba(docs[te])[:, 1]
                folds.append({"repeat": r, "fold": f, "classifier": cname, "accuracy": accuracy_score(y[te], (p >= .5).astype(int)),
                              "F1": f1_score(y[te], (p >= .5).astype(int)), "AUROC": roc_auc_score(y[te], p),
                              "test_texts": [f"{g}:{i}" for g, i in zip(s.genre.values[te], s.sample_index.values[te])]})
    json.dump({"folds": folds, "order": "genre (FlashFiction, ProsePoem) then sample_index; groups = genre|book_title"},
              open(os.path.join(args.out, "tfidf_grouped.json"), "w"), ensure_ascii=False)

    info.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "script_md5": md5(os.path.abspath(__file__)),
                 "inputs_md5": {os.path.basename(p): md5(p) for p in [args.ff_csv, args.pp_csv, args.corpus_table, args.sample, args.word_baseline]},
                 "failures": failures})
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w"), indent=1, ensure_ascii=False)
    print("FAIL" if failures else "PASS", failures[:5], flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
