# SWAN-SF Solar Flare Prediction Pipeline

End-to-end pipeline: **preprocessing → sampling → TCN+Attention model → evaluation**,
using the standard rotating-partition validation protocol for the SWAN-SF benchmark
dataset (Space Weather Analytics for Solar Flares).

## Files

| File | Purpose |
|---|---|
| `config.py` | All paths and hyperparameters — edit this first |
| `swan_sf_loader.py` | Loads the **actual** SWAN-SF raw file format into `(X, y, feature_names)` arrays, with caching |
| `preprocessing.py` | Imputation, outlier capping, correlation-based feature selection, normalization |
| `sampling.py` | SMOTE + RandomUnderSampler class balancing, class-weight computation |
| `model.py` | TCN (dilated causal convolutions) + attention-pooling classifier, in PyTorch |
| `evaluate.py` | TSS, HSS, precision/recall/F1/AUC, confusion matrix |
| `main.py` | Orchestrates the full rotating-partition cross-validation run |

## 1. Download SWAN-SF

Get the dataset from Harvard Dataverse:
**https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EBCFKM**

It ships as 5 partition directories (`partition1` .. `partition5`). Each partition
directory contains **thousands of individual instance files** — this is the real,
unpreprocessed format, as documented by GSU DMLab's official `mvtsdata_toolkit`:

- Each instance is a **tab-delimited** text/CSV file. First column is a `Timestamp`;
  the rest are the SHARP magnetic-field parameters (`TOTUSJH`, `TOTBSQ`, `TOTPOT`,
  `USFLUX`, `MEANGAM`, ... up to ~51 parameters depending on release).
- **Labels are not a column** — they're encoded in the **filename** using `tag[value]`
  syntax, e.g.:
  ```
  lab[N]_id[377]_st[2011-05-01T00:00:00]_et[2011-05-01T12:00:00].csv
  lab[M]_id[1201]_st[...]_et[...].csv
  ```
  `lab` = flare class (`X`, `M`, `C`, `B`, `N`), `id` = active-region identifier.

`swan_sf_loader.py` parses this format directly — no manual conversion step needed.

## 2. Point the pipeline at your download

Unzip/extract SWAN-SF so you have a folder containing `partition1` .. `partition5`,
then edit `config.py`:

```python
RAW_DATA_ROOT = "/mnt/user-data/uploads/SWAN-SF"   # <- change this
PARTITION_DIRS = {
    "p1": os.path.join(RAW_DATA_ROOT, "partition1"),
    ...
}
```

If your extracted folder names or nesting differ, edit `PARTITION_DIRS` directly —
`load_raw_partition()` searches each partition directory **recursively**, so instance
files can be nested in subfolders without any changes needed.

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Run

```bash
python main.py
```

The first run will parse every raw instance file per partition (this is the slow part —
tens of thousands of small files) and **cache the result** as a `.pkl` under
`config.CACHE_DIR`. Subsequent runs load instantly from cache. Delete the relevant
`.pkl` file (or pass `force_reload=True` to `load_all_raw_partitions`) to force
re-parsing, e.g. after re-downloading data.

This will, for each of the 5 partitions held out in turn as the test set:
1. **Preprocess** (impute → cap outliers → select features → normalize), fitting all
   statistics only on the training folds to avoid temporal leakage
2. **Balance** the training set via SMOTE oversampling + random undersampling
3. **Train** the TCN+Attention model with early stopping on validation loss
4. **Evaluate** on the held-out test partition using TSS/HSS (the standard solar-flare
   skill scores, robust to class imbalance) plus precision/recall/F1/AUC

Results per fold and the cross-partition summary (mean ± std TSS/HSS) are saved to
`outputs/cv_results.json`; model checkpoints are saved to `outputs/model_fold_<name>.pt`.

## Key design choices

- **Real raw-format loader, not a converted CSV** — `swan_sf_loader.py` reads SWAN-SF's
  actual per-instance tab-delimited files and parses `tag[value]` filename metadata
  directly (handling nested/paired brackets per the toolkit's documented rule), rather
  than requiring you to pre-convert the dataset.
- If your release uses different tag names than `lab`/`id` (some SWAN-SF variants do),
  edit `infer_label_tag_value()` / `infer_id_tag_value()` in `swan_sf_loader.py` to add
  your tag names to the candidate list — no other code needs to change.
- **Rotating-partition CV, not random k-fold** — SWAN-SF partitions are temporally
  ordered; random shuffling leaks future information into training and inflates scores.
- **Fit-on-train-only** for the scaler, feature selection, and SMOTE/undersampling —
  never fit these on validation/test data.
- **TSS/HSS over raw accuracy** — accuracy is misleading under SWAN-SF's ~95%+ negative
  class dominance.
- **Class-weighted loss + moderate (not 1:1) resampling ratios** — avoids over-relying
  on synthetic SMOTE samples, which don't match real-sample quality.
- **TCN + attention** was chosen over the more commonly benchmarked LSTM/GRU/Transformer
  because it's relatively underused in the SWAN-SF literature, has a long effective
  receptive field via dilated convolutions, trains faster than a full Transformer, and
  the attention layer gives you a per-timestep importance weighting for interpretability.

## Customizing further

- Swap in a different model by editing `model.py` and the `build_model()` call in
  `main.py` — everything else (loading, preprocessing, sampling, evaluation, CV loop)
  is model-agnostic.
- Switch to multiclass (X/M/C/B/N) by changing `config.N_CLASSES` and replacing
  `binarize_label()` in `swan_sf_loader.py` with a multiclass label map.
- If your instance files use a timestamp column name other than `Timestamp`, add it to
  `timestamp_col_candidates` in `read_instance_file()`.
