# When AQI Predicts Its Own Category: A 2x2 Leakage Audit

A 2025 air-quality classification paper reported **99.98% accuracy** predicting six pollution severity categories (`AQI_Bucket`) with a tabular CapsuleNet. When I opened the feature list with **Muhammad Izen Ali** at FAST-NUCES, two pipeline choices jumped right off the page:

1. Numeric `AQI` was still sitting inside the input features `X`, even though `AQI_Bucket` is literally defined by slicing `AQI` into six CPCB threshold bands.
2. Five-neighbor `KNNImputer` was fitted across the entire dataset *before* `train_test_split`, letting held-out test rows influence training imputations.

At first glance, plenty of ML practitioners blame pre-split imputation whenever a tabular benchmark looks suspiciously high. Guessing wasn't enough. We wanted exact paired numbers. So we built a **2x2 factorial audit** across 24,850 labeled Indian city-day sensor records (`seeds 42, 43, 44`), sharing identical stratified 70/30 row indices across all four arms for both **CapsuleNet** and **XGBoost**.

Read the full IEEE-format paper in [`paper/paper.pdf`](paper/paper.pdf) ([LaTeX source](paper/paper.tex)).

---

## The Verdict Across 24 Matched Runs

Pre-split KNN imputation barely moved the needle. Numeric `AQI` inflated accuracy by **14 to 19 percentage points**.

| Arm | `AQI` Column | KNN Imputer Scope | CapsuleNet Acc. (%) | CapsuleNet Macro-F1 (%) | XGBoost Acc. (%) | XGBoost Macro-F1 (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **A** | Retained | Global (pre-split) | 93.00 ± 0.80 | 82.89 ± 1.49 | **99.64 ± 0.07** | **99.51 ± 0.13** |
| **B** | Retained | Train-only | 93.07 ± 0.56 | 82.97 ± 1.49 | **99.65 ± 0.08** | **99.50 ± 0.15** |
| **C** | Withheld | Global (pre-split) | 78.58 ± 0.25 | 77.95 ± 0.26 | 80.51 ± 0.58 | 78.29 ± 0.72 |
| **D** | Withheld | Train-only | **78.79 ± 0.42** | **78.07 ± 0.29** | **80.44 ± 0.63** | **77.89 ± 0.61** |

- **Paired AQI proxy effect:** Keeping `AQI` added **+14.42 points** to CapsuleNet accuracy (`+14.29` under train-only KNN) and **+19.12 points** to XGBoost (`+21.62` points on XGBoost macro-F1!). Decision trees recover exact axis-aligned `AQI` cutoffs almost perfectly (`99.64%`), proving Arm A/B only tests range lookup rather than chemical pollutant modeling.
- **Paired KNN scope effect:** Switching from global pre-split KNN to strict training-only KNN shifted CapsuleNet accuracy by `-0.21` points (without `AQI`) and XGBoost by `+0.07` points. Transductive imputation is still bad pipeline hygiene, yet blaming it without checking target proxies would've missed 99% of the inflation.
- **Trees beat 1D Capsules on clean tabular pollutants:** Without `AQI` (Arm D), untuned `XGBClassifier` (`80.44%`) still edged out dynamic-routing CapsuleNet (`78.79%`) at a fraction of the CPU budget.

---

## Repository Layout

- `src/run_leakage_audit.py`: executes all 24 matched `model x AQI x KNN-scope x seed` fits and exports per-seed metrics, confusion matrices, and CapsuleNet training curves.
- `src/models.py`: 1D convolutional + primary/class capsule dynamic-routing architecture and margin loss in TensorFlow/Keras.
- `src/summarize_audit.py`: computes paired main effects, difference-of-differences interactions, and auto-generates the LaTeX tables and PGFPlots coordinates in `results/`.
- `results/`: raw 24-cell `factorial_runs.csv`, paired contrast summaries, seed-42 confusion matrices, and environment provenance.
- `paper/`: IEEEtran LaTeX manuscript (`paper.tex`, `references.bib`), `make_workflow_fig.py`, and compiled `paper.pdf`.

---

## Reproducing the Audit Locally

Download `city_day.csv` from Rohan Rao's [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) dataset on Kaggle, install dependencies, and run:

```bash
python -m pip install -r requirements.txt
kaggle datasets download -d rohanrao/air-quality-data-in-india -p data --unzip
python src/run_leakage_audit.py --csv data/city_day.csv --out results
python src/summarize_audit.py --results results
```

To rebuild the LaTeX tables and compile the PDF from `paper/`:

```bash
python paper/make_workflow_fig.py
cd paper
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

---

## Authors

Conducted and written by **Muhammad Arbaz Khan** ([@arbazk07](https://github.com/arbazk07)) with co-author **Muhammad Izen Ali** at the Department of Artificial Intelligence, FAST-NUCES, Islamabad.

Released under the [MIT License](LICENSE).
