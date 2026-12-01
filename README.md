# Geometric Comparison of Korean Prose Poetry and Flash Fiction

Code and data for the article *Geometric Comparison of Korean Prose Poetry and Flash Fiction*.

The study compares Korean prose poems and flash fiction of overlapping length. Each text is treated as the sequence of its sentence embeddings (a trajectory), and the trajectory is described by five measures. The same sentences are embedded with three encoders. Genre differences are judged at the level of the book, because texts from the same book are not independent.

The source texts are under copyright and are not included. The steps that read the texts are in `code/requires_source_texts/`, and their outputs (numbers only) are in `data/`. Every number and figure of the article and its Supplementary Information can be recomputed from the files of this repository.

## Contents

```
data/
  corpus_table.csv           one row per text of the corpus: sentence counts, bibliographic record
  sample_rows.csv            the analysis sample: 379 flash-fiction texts and 379 prose poems (written by code/01)
  embeddings/                sentence embeddings of the analysis sample under three encoders; word_baseline.json
  matching_pool/             the five measures and the surface features of the 6,237 texts eligible for matching,
                             fold scores of the word TF-IDF classifiers, and the record of that run
  example_sentence_pairs.csv four sentence pairs written for Table 1 (not taken from the corpus)
  segmentation_record.json, embedding_record.json
                             records written by segment_corpus.py and embed_sample.py
code/
  requires_source_texts/
    segment_corpus.py                sentence segmentation of the texts of the corpus; writes data/corpus_table.csv
    embed_sample.py                  sentence embeddings of the analysis sample under three encoders
    pool_measures_and_baselines.py   measures of every text eligible for matching (as embedded, mean-centred,
                                     whitened; both sentence splits), surface features, word TF-IDF classifiers
  measures_and_statistics.py   the five measures and the per-encoder statistics
  analysis_functions.py        functions shared by 06 to 12: analysis sample, book-level decision rule, matching
                               rule, classifiers
  01_length_matching.py        length matching of the two genres
  02_export_embeddings.py      transformation applied to the encoder outputs (needs the outputs of embed_sample.py,
                               which are not included)
  03_tables.py                 lengths, text-level tests, multivariate comparison, relations between the measures
  04_distribution_statistics.py
  05_sample_composition.py
  06_genre_differences.py      book-level decision rule; variants of the sample, the regression and the measures
  07_sentence_order_shuffle.py the measures against the same sentences in random order
  08_variance_shares_and_book_permutation.py   mixed models; PERMANOVA and spread with book-level permutations
  09_grouped_classification.py classification with folds grouped by book: length and the five measures
  10_spectral_centroid_white_noise.py
  11_matching_pool_analyses.py source-text split, mean-centred and whitened vectors, repeated matching,
                               classification from surface features and word TF-IDF
  12_order_share_and_variant_counts.py
  13_example_sentence_pairs.py cosine similarity of the example pairs (needs sentence-transformers)
  14_figures.py
  run_record.py                software versions and md5 of scripts, data and outputs
outputs/                     output of the scripts above, as reported in the article
environment/                 software environment of the steps that need the source texts
requirements.txt             software environment of the analysis
run_all.sh                   the commands below in one file
LICENSE                      licence of the code (MIT)
LICENSE-DATA                 licence of the data and outputs (CC BY 4.0)
```

## Reproducing the results

The analysis runs in this order: `segment_corpus.py` → `01` → `embed_sample.py` → `02` → `measures_and_statistics.py` → `03` → `04` → `05` → `pool_measures_and_baselines.py` → `06` → `07` → … → `14`. The three scripts in `requires_source_texts/` and `02_export_embeddings.py` need files that are not included; their outputs are in `data/`. The other steps run on the files of this repository.

Python 3.12 with the packages in `requirements.txt` (the embedding files need NumPy 2). Run from the repository root.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python code/01_length_matching.py > outputs/length_matching.txt

E=data/embeddings
python code/measures_and_statistics.py --ff_pkl $E/FlashFiction_embs_ko-sroberta-multitask.pkl --pp_pkl $E/ProsePoem_embs_ko-sroberta-multitask.pkl --out_dir outputs/statistics/ko-sroberta-multitask
python code/measures_and_statistics.py --ff_pkl $E/FlashFiction_embs_bge-m3.pkl --pp_pkl $E/ProsePoem_embs_bge-m3.pkl --out_dir outputs/statistics/bge-m3
python code/measures_and_statistics.py --ff_pkl $E/FlashFiction_embs_me5-large.pkl --pp_pkl $E/ProsePoem_embs_me5-large.pkl --out_dir outputs/statistics/multilingual-e5-large

python code/03_tables.py --out_dir outputs/tables > outputs/tables_log.txt
python code/04_distribution_statistics.py
python code/05_sample_composition.py > outputs/sample_composition.txt
python code/06_genre_differences.py > outputs/genre_differences_log.txt
python code/07_sentence_order_shuffle.py > outputs/sentence_order_shuffle_log.txt
python code/08_variance_shares_and_book_permutation.py > outputs/variance_shares_and_book_permutation_log.txt
python code/09_grouped_classification.py > outputs/grouped_classification_log.txt
python code/10_spectral_centroid_white_noise.py > outputs/spectral_centroid_white_noise_log.txt
python code/11_matching_pool_analyses.py > outputs/matching_pool_analyses_log.txt
python code/12_order_share_and_variant_counts.py > outputs/order_share_and_variant_counts_log.txt
python code/13_example_sentence_pairs.py > outputs/example_sentence_pairs_log.txt
python code/14_figures.py --out_dir outputs/figures
python code/run_record.py
```

`sh run_all.sh` runs the same commands (`PYTHON=<interpreter> sh run_all.sh` to choose the interpreter). The scripts overwrite the files in `outputs/`. On a laptop `07` and `11` take roughly ten minutes each and the other steps a few minutes or less. `13` computes sentence embeddings and needs `sentence-transformers` 5.2.0 and PyTorch 2.9.1, which are not in `requirements.txt`; it downloads the three encoders, and `run_all.sh` leaves it out when the package is not installed.

### Where each table and figure comes from

Files without a folder are in `outputs/tables/`.

| Reported in the article | Script | File |
|---|---|---|
| Table 1, example sentence pairs | `13` | `example_sentence_pairs.csv` |
| Table 2a, stages of the matching | `01` | `outputs/length_matching.txt` |
| Table 2b, lengths of the two genres | `03`, `05` | `length_parity.csv`, `outputs/sample_composition.txt` |
| Table 2c, books, authors, texts per book, translated works | `05`, `12` | `outputs/sample_composition.txt`, `texts_per_book.csv` |
| Table 3 and Supplementary Table S2a, genre differences judged at the level of the book | `06` | `genre_differences_book_level.csv` (rows with `variant` = `main`); medians in `effect_sizes.csv` |
| Table 4, classification of single texts | `09`, `11` | `classification_summary.csv` (majority class, length, five measures), `baseline_classification_summary.csv` (surface features, word TF-IDF) |
| Figures 1 to 4, Supplementary Figures S1 and S2 | `14` | `outputs/figures/` |
| Supplementary Table S1, composition of the pool and the sample | `05` | `outputs/sample_composition.txt` |
| Supplementary Table S2b, the same tests with the text as the unit | `03` | `effect_sizes.csv` |
| Supplementary Table S3, PERMANOVA and spread | `08`, `03`, `measures_and_statistics.py` | `permanova_book_permutation.csv` (book-level permutations), `permanova.csv` and `outputs/statistics/*/Dispersion_Check_5D.csv` (text-level permutations) |
| Supplementary Table S4, correlations and variance inflation factors | `measures_and_statistics.py`, `03` | `outputs/statistics/*/Metric_Orthogonality_Spearman.csv`, `Metric_VIF_5D.csv`, `metric_relations.csv` |
| Supplementary Table S5, distribution statistics | `04` | `outputs/statistics/ko-sroberta-multitask/Distribution_Statistics.csv` |
| Supplementary Table S6, sentence order | `07`, `12` | `sentence_order_shuffle.csv`, `sentence_order_shuffle_per_text.csv`, `order_share.csv` |
| Supplementary Table S7, counts over the variants | `12` | `variant_counts.csv` |
| Supplementary Table S8, variants of the treatment of length | `06`, `11` | `genre_differences_book_level.csv` (`spline_covariates`, `same_segmentation`), `pool_genre_differences.csv` (`source-text split`, `trajectory-length matching, seed 42`), `repeated_matching.csv` (`trajectory-length grid 2 x 1.5`) |
| Supplementary Table S9, variants of the sample and of the draw | `06`, `11` | `genre_differences_book_level.csv` (`without_translated`, `prose_poems_from_2006`, `cluster_by_author`), `repeated_matching.csv` (`source-length grid …`, `pool comparison …`) |
| Supplementary Table S10, variants of the measures and of the embeddings | `06`, `10`, `11` | `measure_definitions.csv`, `spectral_centroid_white_noise.csv`, `spectral_centroid_white_noise_by_length.csv`, `pool_genre_differences.csv` (`mean-centred`, `whitened`) |
| Supplementary Table S11, variance shares and mixed models | `08` | `variance_shares.csv` |
| Supplementary Table S12, paired comparisons and baselines | `09`, `11` | `classification_five_measures_vs_length.csv` and `.txt`, `baseline_classification_summary.csv`, `classification_five_measures_vs_baselines.csv`; fold scores in `classification_folds.csv` and `baseline_classification_folds.csv` |
| Supplementary Methods: sentences longer than the input limit of an encoder, use of the fallback sentence split, texts longer than the 64-point window | `embed_sample.py`, `segment_corpus.py`, `03` | `data/embedding_record.json`, `data/segmentation_record.json`, `spectral_window.csv` |

`outputs/statistics/<encoder>/` also holds the measures of every text of the sample (`Pure_Metrics_Data_Final_5D.csv`; `n_sent` is the trajectory sentence count and `n_sent_matching` the source-text sentence count), the text-level tests per measure (`Final_Summary_Table_5D.csv`), the multivariate test with text-level permutations (`PERMANOVA_Result_5D.txt`) and a log (`Stability_Log.txt`). `outputs/run_record.json` lists the software versions and the md5 of every script, data file and output file of the run that produced `outputs/`.

### The decision rule

In `genre_differences_book_level.csv`, `measure_definitions.csv`, `pool_genre_differences.csv` and `spectral_centroid_white_noise.csv`, a genre difference is `distinguishable` for an encoder when three criteria hold together: the book-level bootstrap 95% interval of Cliff's delta excludes 0 (`book_CI_low`, `book_CI_high`; books resampled within genre, 10,000 resamples), the genre coefficient of the regression on log(1 + T) with book-clustered standard errors has a Benjamini–Hochberg adjusted p below 0.05 over the five measures (`beta`, `p`, `p_BH`), and delta and beta have the same sign. `borderline` marks an adjusted p between 0.03 and 0.07. Positive values of `cliffs_delta` and `beta` mean that the measure is larger in flash fiction.

## Data

### `data/corpus_table.csv`

One row per text of the corpus (2,795 flash-fiction texts, 5,131 prose poems). `row` is the row of the text in its source file; source rows that are not part of the corpus do not appear in the table. The sentence counts are written by `requires_source_texts/segment_corpus.py --rows data/corpus_table.csv`, which segments the listed rows; the bibliographic columns identify the text (book, work, author, publisher, year, series number, ISBN).

| Column | Meaning |
|---|---|
| `genre`, `row` | `FlashFiction` or `ProsePoem`, and the identifier of the text |
| `n_sent_source`, `wps_source` | number of sentences and mean words per sentence when the source text is split as it is; used for matching. After splitting, characters other than Hangul, digits, whitespace and `. ? ! ,` are replaced by spaces in each sentence and sentences of two characters or fewer are dropped |
| `n_sent_traj`, `wps_traj` | the same when characters other than Hangul, digits, whitespace and `. ? ! ,` are replaced by spaces before splitting; these sentences are embedded |
| `book_title`, `work_title`, `author`, `publisher`, `year` | bibliographic record |
| `series`, `series_number` | poetry series and volume number (prose poems) |
| `isbn`, `nationality` | ISBN of the book and nationality of the author (flash fiction) |

### `data/sample_rows.csv`

`01_length_matching.py` matches the texts that have at least five sentences under both splits (the texts eligible for matching: 2,724 flash-fiction texts and 3,513 prose poems) on the source-text sentence count and words per sentence. The analysis sample is 379 texts per genre. `row` refers to `corpus_table.csv`.

### `data/embeddings/`

`<Genre>_embs_<encoder>.pkl` is a pickled dictionary with one entry per text of the analysis sample, in the order of `data/sample_rows.csv`.

| Key | Meaning |
|---|---|
| `embeddings` | list of arrays of shape (trajectory sentences, dimension), one row per sentence, unit length |
| `n_sentences`, `tokens_per_sent` | source-text sentence count and words per sentence (the matching variables) |
| `n_sentences_traj`, `tokens_per_sent_traj` | sentence count and words per sentence of the embedded trajectory |
| `pkl_index`, `corpus_row` | position in the sample and row in `corpus_table.csv` |

Encoders: `jhgan/ko-sroberta-multitask` (768 dimensions), `BAAI/bge-m3` (1,024), `intfloat/multilingual-e5-large` (1,024; file tag `me5-large`).

**The embeddings of each text have been multiplied by an orthogonal matrix drawn at random for that text** (`02_export_embeddings.py`). This keeps every distance, angle and cosine similarity between the sentences of a text, so the five measures and all statistics computed from them are reproduced. The transformation is designed to prevent the copyrighted sentences from being reconstructed from the vectors. The matrices were not stored.

**Limit of the embedding files.** Because the matrix differs from text to text, the vectors of different texts cannot be compared with each other, and they are not in the embedding space of the encoder. An analysis that compares embeddings across texts (a mean vector over the corpus, whitening, a topic or mean-vector baseline, the embeddings of texts outside the analysis sample) needs the source texts. The analyses of this kind that the article reports were computed in `requires_source_texts/pool_measures_and_baselines.py`, and their per-text results are in `data/matching_pool/`.

`word_baseline.json` holds the scores of two word-level classifiers (TF-IDF of the words of the trajectory sentences; random forest and logistic regression) under 10-fold cross-validation with folds of texts. It is written by `requires_source_texts/embed_sample.py`, and `pool_measures_and_baselines.py` reads it to check that it classifies the same documents. The classification reported in the article uses folds grouped by book (`data/matching_pool/tfidf_grouped.json`).

### `data/matching_pool/`

Written by `requires_source_texts/pool_measures_and_baselines.py` for the 6,237 texts eligible for matching. No file contains text.

| File | Content |
|---|---|
| `pool_measures.csv` | the five measures of every eligible text, one row per text, encoder, `split` (`trajectory`, `source`) and `version` of the vectors (`as_embedded`; `mean_centred`: the encoder's mean over all sentences of the pool subtracted, then unit length; `whitened`: centred, multiplied by the inverse square root of the covariance, then unit length). `in_sample` and `sample_index` identify the texts of the analysis sample, `n_sentences` is the sentence count under that split |
| `text_features.csv` | eight surface features of every eligible text: share of characters inside paired quotation marks, standard deviation of words per sentence (source-text split), and per 100 words the counts of full stops, commas, question marks, exclamation marks, ellipses and quotation marks |
| `tfidf_grouped.json` | accuracy, F1 and AUROC of the word TF-IDF classifiers in each of the 100 folds grouped by book, with the identifiers of the test texts of the fold (`<genre>:<sample_index>`) |
| `run_info.json` | software versions, md5 of the input files, results of the checks of the run: the measures of the 758 sampled texts agree with `outputs/statistics/` within 1e-4 (the sentences are batched differently, so the vectors differ by floating-point noise) |

### `data/example_sentence_pairs.csv`

Four pairs of Korean sentences written for Table 1 (same meaning in different words, two consecutive sentences, a metaphor and its plain statement, unrelated sentences). `13_example_sentence_pairs.py` embeds them with the three encoders.

## The five measures

Computed in `code/measures_and_statistics.py` (`compute_5d_metrics`) from the unit-length sentence embeddings e_1, ..., e_T of a text.

| Measure | Column in the output files | Definition |
|---|---|---|
| Displacement | `delta` | Euclidean distance between the last and the first sentence |
| Transition volatility | `surprisal_std` | standard deviation of s_t = -ln((cos(e_t, e_{t+1}) + 1) / 2 + 1e-12) over neighbouring sentences |
| Global resonance | `global_resonance` | mean cosine similarity over all pairs of sentences |
| Curvature | `curvature` | mean angle between successive moves e_{t+1} - e_t; angles that involve a move of length 1e-4 or less are left out, and the measure is undefined with fewer than two angles |
| Spectral centroid | `spec_centroid` | power-weighted mean frequency of the periodogram (64 points) of the mean-removed series of move lengths; shorter series are zero-padded and longer series use their first 64 values |

## Steps that need the source texts

- `segment_corpus.py` splits the texts listed in `data/corpus_table.csv` (`--rows`) into sentences under the two splits and writes `data/corpus_table.csv` and `data/segmentation_record.json` (sentence splitter and its backend, number of texts for which the fallback split was used: none).
- `embed_sample.py` embeds the trajectory sentences of the analysis sample with the three encoders at fixed model revisions and counts the sentences longer than the input limit of each encoder. It writes the encoder outputs that `02_export_embeddings.py` transforms, `data/embeddings/word_baseline.json` and `data/embedding_record.json`.
- `pool_measures_and_baselines.py` segments and embeds every text eligible for matching under both splits, computes the five measures from the vectors as embedded, mean-centred and whitened, counts the surface features in the raw text, and trains the word TF-IDF classifiers with folds grouped by book. It checks its segmentation against `data/corpus_table.csv` and its measures of the sample against `outputs/statistics/`, and writes `data/matching_pool/`.

Sentence splitting uses KSS 6.0.6 with the Mecab backend through konlpy. With a different backend the sentence boundaries differ. The environment of these steps is recorded in `environment/` (conda export, `pip freeze`, the backend selected by KSS, and the Mecab installation). Mecab (mecab-ko 0.996/ko-0.9.2) and its dictionary (mecab-ko-dic) are system packages and have to be installed separately.

## Software

Analysis: Python 3.12.13, NumPy 2.1.2, pandas 2.3.3, SciPy 1.15.3, statsmodels 0.14.6, patsy 1.0.2, scikit-learn 1.7.2, Matplotlib 3.10.8.
Segmentation and embedding: Python 3.10.19, KSS 6.0.6, sentence-transformers 5.2.0, PyTorch 2.9.1.

## Licence

The code (`code/`, `run_all.sh`) is released under the MIT License (`LICENSE`). The data and outputs (`data/`, `outputs/`, `environment/`) are released under the Creative Commons Attribution 4.0 International licence (`LICENSE-DATA`). The source texts remain under the copyright of their authors and publishers and are not part of this repository.
