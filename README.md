# Stillbirth Prediction from Ultrasound Scan Histories

Deep learning experiments that estimate stillbirth risk from the sequence of growth scans taken during a pregnancy. Built during a summer internship at the University of Sydney.

> **Research prototype.** Everything in this repository uses **simulated data**. It has not been clinically validated and must not be used for medical decisions. Much of the code used specifically on real data is not included in this repo for patient confidentiality reasons.

## Overview

Fetal growth restriction is a major risk factor for stillbirth, and it shows up as a trend over several scans rather than in a single measurement. That makes this a sequence problem with two main difficulties:

- **Irregular data:** patients have different numbers of scans, at different weeks.
- **Extreme class imbalance:** the simulated stillbirth rate is 4 in 1,000, so a model that always predicts "live birth" is 99.6% accurate and useless.

## Model

![Model architecture](Final%20Report/Diagrams/full_model.png)

Scan sequence → 2-layer bidirectional LSTM (64 hidden units per direction) → 8-head self-attention → linear layer → one logit.

There are two versions:

| Version | Notebook | Predicts |
|---|---|---|
| Patient-level | `stillborn_test.ipynb` | Once per pregnancy, using all scans |
| Scan-level | `per_week.ipynb` | At every scan, using the scans up to that point |

An XGBoost classifier (`gbm_test.ipynb`) serves as a baseline.

**Features:** scan week, scan centile, estimated fetal weight, change in weight and change in centile since the previous scan, and weeks between the last scan and birth.

**Label:** `Alive` (1 = live birth, 0 = stillbirth).

## Simulated data

`simulate_dataset.ipynb` generates 200,000 pregnancies with 2–6 scans each, from week 18 onwards. Fetal weight is derived from the scan week and centile using a Hadlock-style growth equation. The 800 stillbirths are split evenly between three growth patterns:

| Pattern | Scan centiles |
|---|---|
| Consistently small | Stay around the 5th centile |
| Declining | Start between the 10th and 60th, and fall below the 10th |
| Normal growth | Same as live births |

The third group has no growth signal by design, which limits how many stillbirths any model can detect from growth alone.

## Results

These are the results saved in the notebooks, on simulated data, with stillbirth as the class of interest.

| Model | Evaluated per | ROC AUC | Stillbirth recall | Stillbirth precision |
|---|---|---|---|---|
| XGBoost | scan | 0.921 | 42.7% (243/569) | 100% (243/243) |
| BiLSTM + attention, scan-level | scan | 0.926 | 46.4% (267/576) | 99.3% (267/269) |
| BiLSTM + attention, patient-level* | patient | 0.949 | 72.5% (116/160) | 56.0% (116/207) |

\* Uses an earlier simulated dataset with a known flaw (see below), so it isn't comparable with the other rows.

### Limitations

These scores are optimistic, and shouldn't be read as real-world performance:

- **Future information:** the "weeks between last scan and birth" feature uses the birth date, which isn't known when a prediction would be made. It affects all three models.
- **Flawed early dataset:** in the data behind the patient-level result, 64% of stillbirth patients have a scan dated after birth, compared with 11% of live births. This leaks the outcome. The current generator fixes it.
- **Data splitting:** the XGBoost baseline splits by scan, so one patient can be in both the training and test sets. The LSTM notebooks split by patient. All three fit the feature scaler before splitting.
- **Decision threshold:** the LSTM notebooks apply the 0.5 cut-off to raw logits, which corresponds to a probability of about 0.62.
- **Simplified simulation:** the growth patterns are much cleaner than real pregnancies.

## Repository structure

```
├── simulate_dataset.ipynb   # Generates the simulated dataset
├── gbm_test.ipynb           # XGBoost baseline
├── stillborn_test.ipynb     # Patient-level BiLSTM + attention
├── per_week.ipynb           # Scan-level BiLSTM + attention
├── models/                  # Saved PyTorch weights
└── Final Report/Diagrams/   # Architecture diagrams
```

## Getting started

The notebooks were written with Python 3.11.

```bash
git clone https://github.com/rohanmenon04/design-study-usyd.git
cd design-study-usyd
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy matplotlib scikit-learn torch xgboost openpyxl jupyter
mkdir datasets
jupyter notebook
```

The datasets aren't included because of their size, so generate one first:

1. **`simulate_dataset.ipynb`:** run the imports, then start from the cell beginning `# Constants` and continue to the one that saves `datasets/simulate_dataset2.xlsx`. Skip the cells in between, which load a file that doesn't exist yet.
2. **`gbm_test.ipynb`:** run all cells.
3. **`per_week.ipynb`:** skip the cell that calls `train_model(...)` and load the saved weights instead. The training loop is out of date: it expects three values per batch, but the data loader now returns five. The metrics and prediction plots then run in order; the exploratory cells after them don't.
4. **`stillborn_test.ipynb`:** change the input path to `datasets/simulate_dataset2.xlsx`. To use the saved weights, skip the cross-validation loop but keep the train/test split at the top of that cell. Without an NVIDIA GPU, also add `map_location='cpu'` to the `torch.load` call. Results will differ from the table because the original dataset had the flaw described above.

## Data and privacy

No patient data is included in this repository, many of the notebooks have patient data in the output cells and are hence not committed here.
