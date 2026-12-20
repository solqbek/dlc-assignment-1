# DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Deep Learning in Cybersecurity, Astana IT University.

Binary intrusion detection (BENIGN vs attack) on **CIC-IDS2017**: a data audit, a leakage-free cleaning and split pipeline, two classical baselines, a PyTorch MLP, a single evaluation on the test set, and an experiment that shows what a leaky pipeline does to the numbers.

Repository: https://github.com/solqbek/dlc-assignment-1

## Main results (test set, evaluated once in Task 5)

| Model | PR-AUC | F1 | Recall | FPR | Inference, ms per 10k flows (CPU) |
|---|---|---|---|---|---|
| Logistic regression | 0.9762 | 0.9344 | 0.9405 | 0.01310 | 0.39 |
| **HistGradientBoosting** | **0.99994** | **0.9971** | **0.9962** | **0.00035** | 57.5 |
| MLP, mean ± std over 3 seeds | 0.99983 ± 0.00003 | 0.9949 | 0.9940 | 0.00075 | 6.2 |

The full tables are in [`results/`](results/): [`task5_test_metrics.csv`](results/task5_test_metrics.csv), [`task5_recall_per_label.csv`](results/task5_recall_per_label.csv) and [`task6_naive_vs_clean.csv`](results/task6_naive_vs_clean.csv).

## 1. Data

The dataset is **not** in this repository.

1. Download **`MachineLearningCSV.zip`** (CIC-IDS2017, CSV files with the flow features) from the dataset page of the Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/ids-2017.html
2. Check the archive. It is 235,102,953 bytes, and its MD5 must be `4f83860afbf29cac8163854095bf6cf7`:

   ```powershell
   Get-FileHash MachineLearningCSV.zip -Algorithm MD5
   ```

3. Unzip it into `data/` in the repository root:

   ```powershell
   Expand-Archive MachineLearningCSV.zip -DestinationPath data
   ```

   The result must be **`data/MachineLearningCVE/`** with 8 CSV files (Monday to Friday, 2,830,743 rows in total). The folder name inside the archive is `MachineLearningCVE`, and the path is set in [`common.py`](common.py) (`DATA_DIR`).

## 2. Environment

Python **3.15.2**. Exact versions of all libraries are pinned in [`requirements.txt`](requirements.txt).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

With an NVIDIA GPU (used for Task 4), install the CUDA build of PyTorch first:

```powershell
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

Then install everything else:

```powershell
pip install -r requirements.txt
```

Without a GPU, skip the PyTorch command: `requirements.txt` installs the CPU build and Task 4 runs on the CPU (slower, see Section 5).

## 3. Run order

Run the notebooks **in this order, from the repository root** (the paths in `common.py` are relative to it). Every notebook is executed top to bottom; no result number is typed in by hand.

| # | Notebook | Task | Reads | Writes |
|---|---|---|---|---|
| 1 | [`task-1data-audit.ipynb`](task-1data-audit.ipynb) | Data audit | raw CSV files | (tables in the notebook only) |
| 2 | [`task2-cleaning-splits.ipynb`](task2-cleaning-splits.ipynb) | Cleaning, deduplication, split, preprocessing | raw CSV files | `splits/manifest.csv.gz`, `data/prepared/` |
| 3 | [`task3-baselines.ipynb`](task3-baselines.ipynb) | Logistic regression and gradient boosting | `data/prepared/` (train, val) | `data/models/*.joblib`, `results/task3_*.csv` |
| 4 | [`task4-mlp.ipynb`](task4-mlp.ipynb) | PyTorch MLP, 3 seeds | `data/prepared/` (train, val) | `mlp.py`, `data/models/mlp_seed*.pt`, `results/task4_*` |
| 5 | [`task5-evaluation.ipynb`](task5-evaluation.ipynb) | Thresholds on validation, **the only use of the test set** | all models, `data/prepared/` | `results/task5_*.csv` |
| 6 | [`task6-leakage.ipynb`](task6-leakage.ipynb) | Naive (leaky) pipeline vs clean pipeline | raw CSV files, `hgb.joblib`, `splits/manifest.csv.gz`, `data/prepared/meta_test.csv`, `results/task5_test_metrics.csv` | `results/task6_*.csv` |


Open them in Jupyter or VS Code and use **Restart → Run All**, one notebook after another.

## 4. Seeds and determinism

* `SEED = 42` in [`common.py`](common.py) is used everywhere: `np.random.seed`, every `random_state` in scikit-learn (splits, the 300,000-row tuning subsample, gradient boosting, the error examples of Task 5) and `torch.manual_seed`.
* The MLP is trained with seeds **42, 43 and 44** (results reported as mean ± standard deviation).
* PyTorch runs in deterministic mode: `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=":4096:8"`. Mini-batches are shuffled by a seeded `torch.Generator`.
* On the same hardware a rerun gives identical metrics. On other hardware (another GPU, or the CPU instead of the GPU) the MLP numbers can differ slightly, within normal seed variation. Training and inference **times** always depend on the machine.

## 5. Hardware and run time

All results were produced on:

* CPU: Intel Core i5-12450H (8 cores, 12 threads)
* RAM: 16 GB (enough for every notebook)
* GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB (used only for training the MLP in Task 4)
* OS: Windows 11 Pro

Expected run time on this machine (measured by running all six notebooks in a fresh clone of the repository):

| Notebook | Time |
|---|---|
| Task 1 | about 1 min |
| Task 2 | about 1 min |
| Task 3 | about 5 min |
| Task 4 (GPU) | 11 to 14 min |
| Task 4 (CPU only) | about 1 to 2 hours (estimate, not measured end to end) |
| Task 5 | under 1 min |
| Task 6 | 2 to 4 min |
| **All six (with the GPU)** | **about 21 min** |

The fresh-clone run reproduced every metric in `results/` exactly; only the measured times differed (by up to about 20% between runs, depending on the load of the laptop).

## 6. Repository layout

```
common.py                  shared settings (seed, paths) and data loading
mlp.py                     the MLP class (written by Task 4, used by Task 5)
task-1data-audit.ipynb ... task6-leakage.ipynb   the six notebooks
splits/manifest.csv.gz     the split manifest (see below)
results/                   all result tables and the learning-curve figure
screenshots/Task1 ... Task6   the screenshots for Appendix A of the report
requirements.txt           pinned library versions
data/                      NOT in Git: raw CSV files, prepared splits, trained models
```

**Split manifest** (`splits/manifest.csv.gz`, written by Task 2): one line for each of the 2,199,160 rows kept after cleaning, with

* `row_id`: the position of the row in the raw data (the 8 CSV files concatenated in the order of `FILES` in `common.py`);
* `hash`: the fingerprint of the row's feature values, used for deduplication and the overlap checks;
* `split`: `train`, `val` or `test`.

It shows exactly which raw row went to which split, so the split can be checked or rebuilt without rerunning Task 2.

## 7. Main decisions

* **Destination Port is removed** (Task 2): most attack types use a single port, so the model would learn the port instead of the flow behaviour.
* **Columns first, then duplicates, then the split** (Task 2). Exact duplicates and conflicting rows (the same features with BENIGN and with an attack label) are removed **before** the split, and the preprocessing (median imputer, `log1p`, constant-column removal, scaler) is fitted **on the training set only**. Overlap between the splits: 0 rows.
* **Hyperparameters and decision thresholds are chosen on the validation set**; the test set is loaded only in Task 5, once.
* **Class imbalance:** `class_weight="balanced"` for the baselines, `pos_weight` in the MLP loss.
* **Task 6** rebuilds the pipeline with the three leaky steps (no deduplication, preprocessing fitted on all rows, a random split of the raw rows) and compares it with the clean one.
