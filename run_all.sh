#!/bin/sh
# Runs every step that needs only the files of this repository, in order. Run from the repository root.
set -e
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python}
E=data/embeddings

$PY code/01_length_matching.py > outputs/length_matching.txt
$PY code/measures_and_statistics.py --ff_pkl $E/FlashFiction_embs_ko-sroberta-multitask.pkl --pp_pkl $E/ProsePoem_embs_ko-sroberta-multitask.pkl --out_dir outputs/statistics/ko-sroberta-multitask
$PY code/measures_and_statistics.py --ff_pkl $E/FlashFiction_embs_bge-m3.pkl --pp_pkl $E/ProsePoem_embs_bge-m3.pkl --out_dir outputs/statistics/bge-m3
$PY code/measures_and_statistics.py --ff_pkl $E/FlashFiction_embs_me5-large.pkl --pp_pkl $E/ProsePoem_embs_me5-large.pkl --out_dir outputs/statistics/multilingual-e5-large
$PY code/03_tables.py --out_dir outputs/tables > outputs/tables_log.txt
$PY code/04_distribution_statistics.py
$PY code/05_sample_composition.py > outputs/sample_composition.txt
$PY code/06_genre_differences.py > outputs/genre_differences_log.txt
$PY code/07_sentence_order_shuffle.py > outputs/sentence_order_shuffle_log.txt
$PY code/08_variance_shares_and_book_permutation.py > outputs/variance_shares_and_book_permutation_log.txt
$PY code/09_grouped_classification.py > outputs/grouped_classification_log.txt
$PY code/10_spectral_centroid_white_noise.py > outputs/spectral_centroid_white_noise_log.txt
$PY code/11_matching_pool_analyses.py > outputs/matching_pool_analyses_log.txt
$PY code/12_order_share_and_variant_counts.py > outputs/order_share_and_variant_counts_log.txt
if $PY -c "import sentence_transformers" 2>/dev/null; then
    $PY code/13_example_sentence_pairs.py > outputs/example_sentence_pairs_log.txt
fi
# 14 draws Figure 3 from the tables written by 22, so 15 to 22 run before it
$PY code/15_wild_cluster_bootstrap.py > outputs/wild_cluster_bootstrap_log.txt
$PY code/16_leave_books_out.py > outputs/leave_books_out_log.txt
$PY code/17_dialogue.py > outputs/dialogue_log.txt
$PY code/18_pool_subsets.py > outputs/pool_subsets_log.txt
$PY code/19_block_shuffle_and_order_share.py > outputs/block_shuffle_log.txt
$PY code/20_joint_classification.py > outputs/joint_classification_log.txt
$PY code/21_without_over_limit_texts.py > outputs/without_over_limit_texts_log.txt
$PY code/22_manuscript_tables.py > outputs/manuscript_tables_log.txt
$PY code/14_figures.py --out_dir outputs/figures
$PY code/run_record.py
