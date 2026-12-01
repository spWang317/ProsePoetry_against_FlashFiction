# -*- coding: utf-8 -*-
"""Cosine similarity of the example sentence pairs under the three encoders (Table 1).

Input: data/example_sentence_pairs.csv with the columns id, category, sentence_a, sentence_b. The sentences were
written for the table and are not taken from the corpus.
The encoders, revisions and the sentence prefix are those of the analysis (data/embedding_record.json);
vectors are unit length and the cosine is their dot product.
The script needs sentence-transformers and downloads the three encoders.
Run from the repository root:
    python code/13_example_sentence_pairs.py [--device cpu]
Writes outputs/tables/example_sentence_pairs.csv and outputs/tables/example_sentence_pairs_run_info.json.
"""
import os, json, hashlib, argparse, platform
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/example_sentence_pairs.csv")
    ap.add_argument("--out", default="outputs/tables")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import sentence_transformers, torch
    from sentence_transformers import SentenceTransformer
    rec = json.load(open(os.path.join(ROOT, "data", "embedding_record.json")))
    pairs = pd.read_csv(args.pairs)
    assert {"id", "category", "sentence_a", "sentence_b"} <= set(pairs.columns)
    out = pairs.copy()
    for e in rec["encoders"]:
        model = SentenceTransformer(e["model"], revision=e["revision"], device=args.device)
        if e["tag"] != "ko-sroberta-multitask":
            model.max_seq_length = min(int(model.max_seq_length or 512), 512)
        a = model.encode([e["sentence_prefix"] + s for s in pairs.sentence_a], normalize_embeddings=True)
        b = model.encode([e["sentence_prefix"] + s for s in pairs.sentence_b], normalize_embeddings=True)
        out[f"cosine_{e['tag']}"] = np.sum(a * b, axis=1)
        print(e["tag"], np.round(out[f"cosine_{e['tag']}"].values, 3))
    out.to_csv(os.path.join(args.out, "example_sentence_pairs.csv"), index=False)
    json.dump({"python": platform.python_version(), "torch": torch.__version__,
               "sentence_transformers": sentence_transformers.__version__, "encoders": rec["encoders"],
               "pairs_md5": hashlib.md5(open(args.pairs, "rb").read()).hexdigest()},
              open(os.path.join(args.out, "example_sentence_pairs_run_info.json"), "w"), indent=1, ensure_ascii=False)
    print("written", args.out)


if __name__ == "__main__":
    main()
