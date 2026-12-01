# -*- coding: utf-8 -*-
"""Spectral centroid against white noise and without the 64-point window (Supplementary Table S10d).

For every length L of a series of move lengths in the sample, 100,000 Gaussian white-noise series of length L are
passed through the same periodogram settings as Omega (mean removed, nfft = 64: zero-padding below 64, the first
64 values above). Omega_white(L) is their mean. Per text: Omega - Omega_white(T - 1). A second version of Omega uses
the periodogram of the whole series without padding or truncation (nfft = series length).
Reported per encoder: genre medians of Omega and Omega_white; each version is judged by the decision rule with it in
the place of Omega (BH over the five places).
Run from the repository root:
    python code/10_spectral_centroid_white_noise.py > outputs/spectral_centroid_white_noise_log.txt
Writes outputs/tables/spectral_centroid_white_noise.csv and outputs/tables/spectral_centroid_white_noise_by_length.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from scipy.signal import periodogram
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import MODELS, MEASURES, SEED, load_texts, measures_frame, book_draws, decision_table

N_SIM = 100000


def omega(x, nfft):
    x = x - x.mean()
    f, psd = periodogram(x, fs=1.0, nfft=nfft)
    pos = f > 0
    tot = psd[pos].sum()
    return (f[pos] * psd[pos]).sum() / tot if tot > 1e-12 else 0.0


def white_omega(L, rng, n=N_SIM, chunk=10000):
    """Mean Omega of n Gaussian white-noise series of length L (same periodogram settings), computed in chunks."""
    tot = 0.0
    for k in range(0, n, chunk):
        x = rng.standard_normal((min(chunk, n - k), L))
        x = x - x.mean(axis=1, keepdims=True)
        f, psd = periodogram(x, fs=1.0, nfft=64, axis=-1)
        pos = f > 0
        num, den = (psd[:, pos] * f[pos]).sum(axis=1), psd[:, pos].sum(axis=1)
        tot += np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0).sum()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, white = [], {}
    rng = np.random.default_rng(SEED)
    for label, _ in MODELS:
        texts = load_texts(label, synthetic=args.synthetic)
        df = measures_frame(texts, label, check=not args.synthetic).reset_index(drop=True)
        om_nopad = []
        for t in texts:
            a = np.linalg.norm(t["embs"][1:] - t["embs"][:-1], axis=1)
            L = len(a)
            if L not in white:
                white[L] = white_omega(L, rng)
            om_nopad.append(omega(a, None))
        df["omega_white"] = [white[t["T"] - 1] for t in texts]
        df["omega_minus_white"] = df.spec_centroid - df.omega_white
        df["omega_unpadded"] = om_nopad
        draws = book_draws(df)
        base = [(m, m, "log_n_sent") for m in MEASURES]
        for col in ["omega_minus_white", "omega_unpadded"]:
            specs = [("spec_centroid", col, "log_n_sent") if m == "spec_centroid" else (m, c, cv) for m, c, cv in base]
            t = decision_table(df, draws, specs=specs)
            r = {"encoder": label, **t[t.measure == "spec_centroid"].iloc[0].to_dict()}
            for g, gl in [("FlashFiction", "FF"), ("ProsePoem", "PP")]:
                x = df[df.genre == g]
                r[f"median_omega_{gl}"] = x.spec_centroid.median(); r[f"median_omega_white_{gl}"] = x.omega_white.median()
                r[f"share_below_white_{gl}"] = float((x.spec_centroid < x.omega_white).mean())
                r[f"median_{col}_{gl}"] = x[col].median()
            rows.append(r); print({k: r[k] for k in ["encoder", "column", "cliffs_delta", "p_BH", "distinguishable"]})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "spectral_centroid_white_noise.csv"), index=False)
    pd.Series(white, name="omega_white").rename_axis("series_length").to_csv(os.path.join(args.out, "spectral_centroid_white_noise_by_length.csv"))
    print("written", args.out)


if __name__ == "__main__":
    main()
