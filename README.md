# EEG + PCA re-evaluation (article code)

Code for the article derived from the MSc dissertation "Aprendizado de máquina usando PCA em dados de atividade cerebral" (FURG, 2022).

## Run

1. Download `eeg-data.csv` from https://www.kaggle.com/datasets/berkeley-biosense/synchronized-brainwave-dataset (Kaggle login required).
2. Install: `python -m pip install -r requirements.txt`
3. Main analysis: `python run_experiments.py --data eeg-data.csv --out results`
4. Sensitivity analysis (good contact only): `python run_experiments.py --data eeg-data.csv --out results_q0 --quality-max 0`
5. Figures for the manuscript: `python make_figures.py` (writes `jbcs/fig*.pdf`)

`--synthetic N` only checks that the pipeline runs. Its outputs are labelled SYNTHETIC and must never be reported.

## Outputs (in `--out`)

| File | Fills in the article |
| --- | --- |
| `dataset_summary.json`, `windows_per_subject.csv` | Section 3.1, Table 2 |
| `summary.csv` | Table 3 and Figure 2 (mean and SD per protocol, representation, PCA, classifier) |
| `per_split.csv` | Every split's metrics; Figure 3 |
| `pca_variance.csv` | Explained variance paragraph |
| `wilcoxon_pca_vs_none_loso.csv` | Paired tests, Holm-corrected |
| `permutation_best_loso.json` | Best LOSO configuration and permutation p-value |

The full run takes from tens of minutes to a few hours, depending on the machine; LOSO with SVM on the raw 512 samples is the slowest part.

## Results in this repository

`results/` (all windows) and `results_q0/` (signal quality 0 only) were produced on the full Kaggle file (1,870 math/relax windows from 30 participants) with these versions:

| Package | Version |
| --- | --- |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |

`requirements.txt` was later updated to pandas 3.1.2 and scikit-learn 1.10.0. The results were not regenerated with those versions, so small differences are possible when you re-run.
