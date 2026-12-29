# -*- coding: utf-8 -*-
"""Texts of the analysis sample that contain a trajectory sentence longer than the input limit of the primary encoder.

Needs the source texts (not included). The texts are segmented as in pool_measures_and_baselines.py and checked
against data/corpus_table.csv; the trajectory sentences are tokenised with the tokenizer of ko-sroberta-multitask
(special tokens included, no truncation) and the sentences longer than the input limit of the model are counted.
The output holds genre, row and counts only (no text).

    python code/requires_source_texts/list_over_limit_texts.py --ff_csv <file> --pp_csv <file> \
        --corpus_table data/corpus_table.csv --sample data/sample_rows.csv --out data/over_limit_texts.csv
"""
import os, sys, json, argparse, hashlib, platform, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment_corpus import segment_texts, words_per_sentence, TEXT_COL

MODEL, REVISION = "jhgan/ko-sroberta-multitask", "8fca7c9c98c26599be0e14b9916b11a756a26f19"
EXPECTED_SENTENCES, EXPECTED_OVER = 19730, 17       # data/embeddings/embedding_record.json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff_csv", required=True); ap.add_argument("--pp_csv", required=True)
    ap.add_argument("--corpus_table", required=True); ap.add_argument("--sample", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--kss_backend", default="auto")
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL, device="cpu", revision=REVISION)
    limit = int(model.max_seq_length)
    corpus = pd.read_csv(args.corpus_table, low_memory=False).set_index(["genre", "row"])
    sample = pd.read_csv(args.sample)
    raw = {"FlashFiction": pd.read_csv(args.ff_csv, low_memory=False), "ProsePoem": pd.read_csv(args.pp_csv, low_memory=False)}
    rows, n_sent, n_over = [], 0, 0
    for genre in ["FlashFiction", "ProsePoem"]:
        s = sample[sample.genre == genre].sort_values("sample_index")
        texts = raw[genre].loc[s.row.values, TEXT_COL[genre]].fillna("").tolist()
        for r, seg in zip(s.itertuples(), segment_texts(texts, args.workers, args.kss_backend, genre)):
            c = corpus.loc[(genre, int(r.row))]
            if len(seg["traj"]) != int(c.n_sent_traj) or abs(words_per_sentence(seg["traj"]) - float(c.wps_traj)) > 1e-9:
                sys.exit(f"segmentation differs from corpus_table: {genre} row {int(r.row)}")
            ids = model.tokenizer(seg["traj"], add_special_tokens=True, truncation=False, padding=False)["input_ids"]
            over = sum(len(x) > limit for x in ids)
            n_sent += len(ids); n_over += over
            if over:
                rows.append({"genre": genre, "row": int(r.row), "n_sentences": len(ids), "n_over_limit": int(over)})
    print(json.dumps({"max_seq_length": limit, "n_sentences": n_sent, "n_over_limit": n_over, "texts": len(rows)}))
    if (n_sent, n_over) != (EXPECTED_SENTENCES, EXPECTED_OVER):
        sys.exit(f"FAIL: counts differ from embedding_record.json ({EXPECTED_SENTENCES} sentences, {EXPECTED_OVER} over the limit)")
    pd.DataFrame(rows, columns=["genre", "row", "n_sentences", "n_over_limit"]).to_csv(args.out, index=False)
    import kss, transformers, sentence_transformers
    md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(), "kss": kss.__version__,
               "kss_backend": args.kss_backend, "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
               "model": MODEL, "revision": REVISION, "max_seq_length": limit, "n_sentences": n_sent, "n_over_limit": n_over,
               "inputs_md5": {os.path.basename(p): md5(p) for p in [args.ff_csv, args.pp_csv, args.corpus_table, args.sample]},
               "script_md5": md5(os.path.abspath(__file__))}, open(os.path.splitext(args.out)[0] + "_run_info.json", "w"), indent=1)
    print("PASS, written", args.out)


if __name__ == "__main__":
    main()
