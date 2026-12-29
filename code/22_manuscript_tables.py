# -*- coding: utf-8 -*-
"""Tables of the article assembled from the outputs of the other scripts: Table 3, the counts of Supplementary Table S7,
and the seven checks of Table 4 (a difference that meets all seven under the same two or more encoders is called
robust). No measure is computed here.

Run from the repository root:
    python code/22_manuscript_tables.py > outputs/manuscript_tables_log.txt
Writes outputs/tables/table3_draws.csv, table3_sample.csv, variants_by_measure.csv and robust_differences.csv.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_functions import MODELS, MEASURES

ap = argparse.ArgumentParser()
ap.add_argument("--tables", default="outputs/tables"); ap.add_argument("--new", default=None, help="folder of the outputs of 15 to 21, if different")
ap.add_argument("--out", default="outputs/tables")
args = ap.parse_args()
old = lambda f: pd.read_csv(os.path.join(args.tables, f)); new = lambda f: pd.read_csv(os.path.join(args.new or args.tables, f))
K = ["encoder", "measure"]; ENC = [l for l, _ in MODELS]; THREE = ["delta", "curvature", "global_resonance"]
ps = lambda d: (d + 1) / 2                       # probability of superiority

# Table 3, redrawn samples: draws within the matching cells, and the interval from resampled books of the eligible texts
rep = old("repeated_matching.csv")
grid = lambda name: rep[rep.draws == name].set_index(K)
src, traj = grid("source-length grid 2 x 1.5"), grid("trajectory-length grid 2 x 1.5")
pb = new("pool_book_bootstrap.csv").set_index(K)
a = pd.DataFrame({"median_delta": src.median_delta, "CI_low": pb.CI_low, "CI_high": pb.CI_high,
                  "P_FF_above_PP": ps(src.median_delta), "P_CI_low": ps(pb.CI_low), "P_CI_high": ps(pb.CI_high),
                  "draws_2.5": src["delta_2.5"], "draws_97.5": src["delta_97.5"], "share_of_draws_meeting": src.share_passing})
a = a.loc[[(e, m) for e in ENC for m in MEASURES]]; assert a.notna().all().all()
a.reset_index().to_csv(os.path.join(args.out, "table3_draws.csv"), index=False)

# Table 3, analysis sample and mixed model
g = old("genre_differences_book_level.csv"); main = g[g.variant == "main"].set_index(K)
wild = new("wild_cluster_bootstrap.csv").set_index(K)
med = old("effect_sizes.csv").rename(columns={"metric": "measure"}).set_index(K)
mix = old("variance_shares.csv"); mix = mix[mix.group == "book"].set_index(K).copy()
for e in ENC:
    mix.loc[[(e, m) for m in MEASURES], "p_BH"] = multipletests(mix.loc[[(e, m) for m in MEASURES], "p_genre"].values, method="fdr_bh")[1]
b = pd.DataFrame({"median_FF": med.FF_median, "median_PP": med.PP_median, "cliffs_delta": main.cliffs_delta, "book_CI_low": main.book_CI_low,
                  "book_CI_high": main.book_CI_high, "P_FF_above_PP": ps(main.cliffs_delta), "P_CI_low": ps(main.book_CI_low), "P_CI_high": ps(main.book_CI_high),
                  "beta": main.beta, "beta_CI_low": main.beta_CI_low, "beta_CI_high": main.beta_CI_high, "p_BH_CR1": main.p_BH, "p_BH_wild": wild.p_wild_BH,
                  "met_with_CR1": main.distinguishable.astype(bool), "met_with_wild": wild.criteria_met_with_wild.astype(bool),
                  "mixed_beta_sd_units": mix.beta_genre_sd_units, "mixed_p": mix.p_genre, "mixed_p_BH": mix.p_BH})
b["met_with_both"] = b.met_with_CR1 & b.met_with_wild
b = b.loc[[(e, m) for e in ENC for m in MEASURES]]; assert b.notna().all().all()
b.reset_index().to_csv(os.path.join(args.out, "table3_sample.csv"), index=False)

# Supplementary Table S7: encoders that meet the three criteria, and encoders with the direction of the main analysis
pool, defs = old("pool_genre_differences.csv"), old("measure_definitions.csv").rename(columns={"analysis": "variant"})
have = lambda f: os.path.exists(os.path.join(args.new or args.tables, f))
cells = pd.concat([g, pool, defs] + [new(f).assign(variant=v) for f, v in [
    ("largest_book_left_out.csv", "largest_book_left_out"), ("dialogue_covariate.csv", "dialogue_covariate"),
    ("texts_without_dialogue.csv", "texts_without_quotation_marks"), ("without_over_limit_texts.csv", "without_over_limit_texts")] if have(f)], ignore_index=True)
assert not cells.duplicated(["variant"] + K).any()
cells["same_direction"] = [np.sign(d) == np.sign(main.cliffs_delta[(e, m)]) for d, e, m in zip(cells.cliffs_delta, cells.encoder, cells.measure)]
rows = []
for v in cells.variant.unique():
    r = {"variant": v}
    for m in THREE:
        c = cells[(cells.variant == v) & (cells.measure == m)]
        assert len(c) in (0, 3)
        r[m + "_encoders_meeting"] = int(c.distinguishable.sum()) if len(c) else np.nan
        r[m + "_encoders_same_direction"] = int(c.same_direction.sum()) if len(c) else np.nan
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(args.out, "variants_by_measure.csv"), index=False)

# Table 4: the seven checks per encoder; robust = all seven hold under the same encoder, for at least two encoders
met = lambda v: cells[cells.variant == v].set_index(K).distinguishable.astype(bool)
c = pd.DataFrame({"main_CR1_and_wild": b.met_with_both, "largest_book_left_out": met("largest_book_left_out"),
                  "pool_interval_excludes_0": (a.CI_low > 0) | (a.CI_high < 0), "most_draws": src.share_passing > .5,
                  "most_draws_trajectory_length": traj.share_passing > .5, "source_text_split": met("source-text split"),
                  "dialogue_covariate": met("dialogue_covariate")}).loc[[(e, m) for m in THREE for e in ENC]]
c["all_parts"] = c.all(axis=1)
c["robust"] = c.groupby(level="measure").all_parts.transform("sum") >= 2
c.reset_index().to_csv(os.path.join(args.out, "robust_differences.csv"), index=False)
print("written", args.out)
