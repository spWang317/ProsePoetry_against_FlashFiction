# -*- coding: utf-8 -*-
"""Functions shared by the scripts 06 to 12: the analysis sample, the book-level decision rule, the matching rule
and the classifiers.

Reads data/corpus_table.csv and data/embeddings/*.pkl.
With synthetic=True the embeddings are replaced by random unit vectors of the same shapes (a run of the code that
does not depend on the data).
"""
import os, sys, pickle
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path.insert(0, os.path.join(ROOT, "code"))
from measures_and_statistics import compute_5d_metrics, ZERO_STEP   # noqa: E402

MODELS = [("ko-sroberta-multitask", "ko-sroberta-multitask"), ("bge-m3", "bge-m3"),
          ("multilingual-e5-large", "me5-large")]                    # (label, file tag)
MEASURES = ["delta", "surprisal_std", "global_resonance", "curvature", "spec_centroid"]
SEED = 42
N_BOOT = 10000


# ------------------------------------------------------------------ data
def load_texts(model_label, synthetic=False):
    """One dict per text of the analysis sample: embeddings and metadata."""
    tag = dict(MODELS)[model_label]
    corpus = pd.read_csv(os.path.join(ROOT, "data", "corpus_table.csv"), low_memory=False)
    corpus = corpus.set_index(["genre", "row"])
    rng = np.random.default_rng(12345 + [m for m, _ in MODELS].index(model_label))   # a different stream per encoder
    texts = []
    for genre in ["FlashFiction", "ProsePoem"]:
        d = pickle.load(open(os.path.join(ROOT, "data", "embeddings", f"{genre}_embs_{tag}.pkl"), "rb"))
        for i, e in enumerate(d["embeddings"]):
            e = np.asarray(e)                       # as stored (float32), as in outputs/statistics/
            if synthetic:
                e = rng.standard_normal(e.shape).astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True)
            row = int(d["corpus_row"][i])
            c = corpus.loc[(genre, row)]
            assert e.shape[0] == int(d["n_sentences_traj"][i]) == int(c["n_sent_traj"])
            texts.append({
                "genre": genre, "is_flash": int(genre == "FlashFiction"), "pkl_index": int(d["pkl_index"][i]),
                "row": row, "embs": e, "T": e.shape[0], "log_n_sent": float(np.log1p(e.shape[0])),
                "wps_traj": float(d["tokens_per_sent_traj"][i]), "n_sent_source": int(d["n_sentences"][i]),
                "wps_source": float(d["tokens_per_sent"][i]),
                "book": f"{genre}|{c['book_title']}", "author": str(c["author"]),
                "nationality": c["nationality"] if genre == "FlashFiction" else "한국",
                "year": int(c["year"]),
            })
    return texts


def measures_frame(texts, model_label=None, check=True):
    """The five measures of every text with its metadata. With check, the values are compared with those written by
    measures_and_statistics.py (outputs/statistics/<encoder>/)."""
    rows = []
    for t in texts:
        m = compute_5d_metrics(t["embs"])
        rows.append({**{k: v for k, v in t.items() if k != "embs"}, **{k: m[k] for k in MEASURES}})
    df = pd.DataFrame(rows)
    if check and model_label is not None:
        ref = pd.read_csv(os.path.join(ROOT, "outputs", "statistics", model_label, "Pure_Metrics_Data_Final_5D.csv"))
        j = df.merge(ref, on=["genre", "pkl_index"], suffixes=("", "_ref"))
        assert len(j) == len(df) == 758
        for k in MEASURES:
            assert np.nanmax(np.abs(j[k] - j[k + "_ref"])) < 1e-6, k
            assert (j[k].isna() == j[k + "_ref"].isna()).all(), k
    return df


# ------------------------------------------------------------------ statistics
def cliffs_delta(a, b):
    """P(a > b) - P(a < b), ties counted as neither."""
    a = np.asarray(a, float); b = np.sort(np.asarray(b, float))
    lt = np.searchsorted(b, a, side="left")            # number of b below each a
    le = np.searchsorted(b, a, side="right")           # number of b at or below each a
    return (lt.sum() - (len(b) - le).sum()) / (len(a) * len(b))


def book_draws(df, n=N_BOOT, seed=SEED):
    """Positional index arrays of book-level bootstrap resamples (books drawn with replacement within
    each genre, as many draws as the genre has books; all texts of a drawn book enter). df needs a RangeIndex."""
    assert (df.index == np.arange(len(df))).all()
    rng = np.random.default_rng(seed)
    groups = {g: [x.index.values for _, x in df[df.genre == g].groupby("book", sort=True)]
              for g in ["FlashFiction", "ProsePoem"]}
    out = []
    for _ in range(n):
        ff = np.concatenate([groups["FlashFiction"][i] for i in rng.integers(0, len(groups["FlashFiction"]), len(groups["FlashFiction"]))])
        pp = np.concatenate([groups["ProsePoem"][i] for i in rng.integers(0, len(groups["ProsePoem"]), len(groups["ProsePoem"]))])
        out.append((ff, pp))
    return out


def delta_with_book_ci(df, col, draws):
    """Cliff's delta (flash fiction vs prose poetry) and its book-level percentile interval; NaN values are left out."""
    assert (df.index == np.arange(len(df))).all()
    v = df[col].values.astype(float)
    isff = (df.genre == "FlashFiction").values
    ok = lambda x: x[np.isfinite(x)]
    obs = cliffs_delta(ok(v[isff]), ok(v[~isff]))
    boot = np.array([cliffs_delta(ok(v[a]), ok(v[b])) for a, b in draws])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return obs, lo, hi


def cluster_ols(df, col, cluster="book", covars="log_n_sent"):
    """Genre coefficient with cluster-robust standard errors (t with G - 1 degrees of freedom)."""
    d = df[np.isfinite(df[col])].copy()
    g = pd.factorize(d[cluster])[0]
    fit = smf.ols(f"{col} ~ is_flash + {covars}", data=d).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
    lo, hi = fit.conf_int().loc["is_flash"]
    return fit.params["is_flash"], lo, hi, fit.pvalues["is_flash"]


def decision_table(df, draws, cluster="book", covars="log_n_sent", specs=None):
    """The decision rule, per encoder: (a) the book-level bootstrap CI of Cliff's delta excludes 0, (b) the genre
    coefficient (book-clustered standard errors) has a BH-adjusted p below 0.05 over the five places, and (c) delta
    and beta have the same sign. specs: list of (place, column, covariates); default: the five measures with `covars`.
    A place whose BH-adjusted p lies in [0.03, 0.07] is marked as borderline."""
    specs = specs or [(m, m, covars) for m in MEASURES]
    rows = []
    for slot, col, cv in specs:
        obs, lo, hi = delta_with_book_ci(df, col, draws)
        b, blo, bhi, p = cluster_ols(df, col, cluster, cv)
        rows.append({"measure": slot, "column": col, "covariates": cv,
                     "n_FF": int((df.genre == "FlashFiction").sum()), "n_PP": int((df.genre == "ProsePoem").sum()),
                     "cliffs_delta": obs, "book_CI_low": lo, "book_CI_high": hi,
                     "beta": b, "beta_CI_low": blo, "beta_CI_high": bhi, "p": p})
    t = pd.DataFrame(rows)
    t["p_BH"] = multipletests(t.p.values, method="fdr_bh")[1]
    t["distinguishable"] = (((t.book_CI_low > 0) | (t.book_CI_high < 0)) & (t.p_BH < 0.05)
                            & (np.sign(t.cliffs_delta) == np.sign(t.beta)))
    t["borderline"] = t.p_BH.between(0.03, 0.07)
    return t


# ------------------------------------------------------------------ matching
def stratified_match(a, b, seed=SEED, s_col="T", d_col="wps_traj", s_step=2, d_step=1.5, min_per_bin=2):
    """The matching rule of 01_length_matching.py applied to the given length columns."""
    a, b = a.copy(), b.copy()
    s_bins = np.arange(np.floor(min(a[s_col].min(), b[s_col].min())), np.ceil(max(a[s_col].max(), b[s_col].max())) + s_step, s_step)
    d_bins = np.arange(np.floor(min(a[d_col].min(), b[d_col].min())), np.ceil(max(a[d_col].max(), b[d_col].max())) + d_step, d_step)
    for x in (a, b):
        x["key"] = pd.cut(x[s_col], bins=s_bins, include_lowest=True).astype(str) + "|" + pd.cut(x[d_col], bins=d_bins, include_lowest=True).astype(str)
    out = []
    for k in sorted(set(a.key) & set(b.key)):
        sa, sb = a[a.key == k], b[b.key == k]
        n = min(len(sa), len(sb))
        if n < min_per_bin:
            continue
        out += [sa.sample(n=n, random_state=seed), sb.sample(n=n, random_state=seed)]
    return pd.concat(out).drop(columns="key")


# ------------------------------------------------------------------ classification
REPEATS, K = 10, 10      # stratified group 10-fold cross-validation, repeated with seeds 0-9
CLASSIFIERS = {
    "random forest": lambda: make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=SEED, class_weight="balanced")),
    "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
}


def scores(clf, X, y, tr, te):
    clf.fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    return {"accuracy": accuracy_score(y[te], (p >= 0.5).astype(int)), "F1": f1_score(y[te], (p >= 0.5).astype(int)),
            "AUROC": roc_auc_score(y[te], p)}


def nadeau_bengio(d, test_train_ratio, k_times_r):
    """Mean of the paired differences d with the corrected repeated cross-validation t interval and p."""
    d = np.asarray(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt((1.0 / k_times_r + test_train_ratio) * v)
    q = t_dist.ppf(0.975, k_times_r - 1)
    return m, m - q * se, m + q * se, 2 * t_dist.sf(abs(m / se), k_times_r - 1)
