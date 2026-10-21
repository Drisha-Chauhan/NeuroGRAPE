# Neuro-GRAPE: Cross-Modality Foundation Model with Group-Robust Adaptive Pretraining for Neural Data

## Research Problem

Neural recordings from EEG and MEG capture different aspects of the same underlying brain activity. Machine learning models trained on such data often optimize average performance, which can mask poor generalization within specific subgroups — for example one recording modality, one experimental condition, or one participant cohort. This is the **worst-group problem** in neural decoding.

**GRAPE** (Group-Robust Adaptive Pretraining with Entropy) is a method that uses dynamic data-mixture optimization inspired by Group Distributionally Robust Optimization (Group-DRO). During training, it tracks per-group losses and up-weights groups that are performing poorly, forcing the model to improve on hard subgroups rather than riding easy ones.

## Hypothesis

> Dynamically adapting sampling weights based on per-group training loss (GRAPE-inspired Group-DRO) improves worst-group performance compared with uniform and fixed nonuniform sampling, when learning from simultaneously recorded EEG and MEG.

## Dataset

**OpenNeuro ds008861 v1.0.1** — *MEG+EEG and Structural MRI Dataset: Attended and Ignored Speech-Like Sounds*

- **Participants:** 30 healthy adults (age 20–41), anonymized as G002–G033.
- **Acquisition:** Simultaneous MEG (Elekta Neuromag VectorView, 306 sensors) and EEG (57 connected electrodes), 1000 Hz, 50 Hz notch.
- **Session:** `ses-vowels`, two runs per participant:
  - `task-attended`: participants detected a 50-ms silent gap in the stimulus.
  - `task-ignored`: participants passively watched a silent video while stimuli played.
- **Stimuli:** Four synthetic vowel-like sound categories: `pv` (periodic vowel), `nv` (non-periodic vowel), `pn` (periodic non-vowel), `nn` (non-periodic non-vowel).
- **Task:** 4-class stimulus category classification from stimulus-locked epochs.
- **S3 Base:** `https://s3.amazonaws.com/openneuro.org/ds008861/`

### Verified facts (from metadata audit)

- 21 of 22 single-run subjects have EEG+MEG in both conditions. G014 is MEG-only (excluded).
- EEG channel counts vary: 57 or 60 across subjects.
- All 30 subjects have 110 onset events per condition, balanced ~25% per class.
- Bad channels are MEG-only (4–9 per subject), no bad EEG channels.
- Structural MRI is T1w anatomical, not fMRI.

## Quick Start: Google Colab Workflow

### 1. Open the Colab notebook

1. Go to [Google Colab](https://colab.research.google.com).
2. File → Open notebook → GitHub tab.
3. Search for `Drisha-Chauhan/NeuroGRAPE` and select `notebooks/NeuroGRAPE_Colab.ipynb`.
4. Set runtime type: Runtime → Change runtime type → T4 GPU (optional but faster).

### 2. Run the notebook top-to-bottom

The notebook has these stages:

| Stage | What it does | Time (pilot) |
|-------|-------------|-------------|
| A | Clone repo, install deps, mount Google Drive | ~2 min |
| B | Download FIF recordings from OpenNeuro S3 to Colab | ~10–30 min |
| C | Inspect metadata, preprocess with MNE, cache as NPZ | ~5–10 min |
| D | Forward/backward sanity check on real data | ~30 sec |
| E | Train all 3 strategies (uniform, fixed, adaptive) | ~10–30 min |
| F | Evaluate, generate plots, save JSON report to Drive | ~1 min |

### 3. Pilot mode vs Full mode

- **Pilot mode** (default): 4 subjects (G002, G003, G010, G013), 10 epochs. Technical feasibility test only — NOT evidence for or against the hypothesis.
- **Full mode**: 20+ subjects, 30 epochs. Select `full` in the mode dropdown.

### 4. Where outputs are saved

```
Google Drive/
└── NeuroGRAPE/
    └── outputs/
        ├── metrics/          # JSON result files
        ├── plots/            # PNG plots
        └── checkpoints/      # PyTorch model checkpoints
```

Colab runtime (temporary, lost on disconnect):
```
/content/data/raw/       # downloaded FIF files
/content/data/processed/ # cached NPZ epochs
```

### 5. Resume after disconnect

Re-run the notebook from the top. Downloaded and preprocessed files will be skipped automatically. Checkpoints and metrics in Google Drive persist.

## Local Development Workflow

### Division of work

- **Your laptop (Kiro/VS Code):** Write code, debug, run tests, maintain documentation.
- **Google Colab:** Download data, preprocess, train models, run experiments.
- **GitHub:** Store source code, configs, notebooks, documentation.

### Install dependencies locally

```bash
pip install -r requirements.txt
```

### Run tests locally (no data download needed)

```bash
python run_tests.py
```

Tests cover: preprocessing logic, Group-DRO weight updates, model architecture, evaluation metrics, participant split disjointness, EEG availability handling, Colab path compatibility, and download resume logic.

### Run synthetic smoke experiment locally

```bash
python run_smoke_experiment.py
```

This creates synthetic data, trains all 3 strategies for 15 epochs, and generates plots. No FIF download required.

## Experimental Groups

Groups are defined by the Cartesian product of **modality × condition**:

| Group ID | Modality | Condition |
|----------|----------|-----------|
| 0 | EEG | attended |
| 1 | EEG | ignored |
| 2 | MEG (grad) | attended |
| 3 | MEG (grad) | ignored |

Subject-level splits ensure no participant appears in both train and test sets (preventing subject leakage).

## Group-DRO Algorithm (GRAPE-Inspired)

After each training epoch:

1. Compute per-group losses: `L_k = mean loss over group-k samples`
2. Update log-weights: `log_q_k ← log_q_k + η · L_k`
3. Normalize: `q ← softmax(log_q_k)`
4. Use `q` to build the sampling distribution for the next epoch

Group-DRO weights are computed from **training-group losses only**. Validation and test losses never update weights. Weights are logged every epoch.

## Limitations

1. **Pilot scale:** Pilot uses 2 training participants — results are NOT generalizable.
2. **No spatial filtering:** We do not apply Maxwell filtering (tSSS). We rely on SSP projectors stored in the FIF files.
3. **EEG quality:** The dataset README notes EEG was not used in the original preprocessing. EEG quality may be lower than MEG.
4. **Group count:** Only 4 groups (2 modalities × 2 conditions).
5. **Model size:** A small 1-D CNN, not a foundation model.
6. **One training subject:** The pilot has only 2 training subjects. Full mode with 8+ training subjects is needed for any meaningful conclusion.

## Repository Structure

```
NeuroGRAPE/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── default.yaml          # synthetic smoke test config
│   ├── real_data.yaml        # real-data config (laptop paths)
│   └── colab.yaml            # Colab config (Linux paths, Drive outputs)
├── notebooks/
│   └── NeuroGRAPE_Colab.ipynb  # end-to-end Colab workflow
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py  # BIDS inspection, download pilot files
│   │   ├── preprocess.py      # synthetic data preprocessing
│   │   ├── preprocess_real.py # real FIF preprocessing (MNE)
│   │   └── dataset.py         # PyTorch Dataset + group definitions
│   ├── models/
│   │   ├── encoders.py        # EEG and MEG 1-D CNN encoders
│   │   └── fusion.py          # shared representation + classifier
│   ├── optimization/
│   │   └── group_dro.py       # Group-DRO adaptive weight updates
│   ├── train.py               # training loop (all strategies)
│   ├── evaluate.py            # per-group + worst-group metrics
│   ├── baselines.py           # run all three baselines
│   └── plot_results.py        # learning curves, weight trajectories
├── tests/
│   ├── test_preprocess.py
│   ├── test_group_dro.py
│   ├── test_model.py
│   ├── test_evaluate.py
│   ├── test_training.py       # integration tests (synthetic data)
│   ├── test_real_data.py      # real-data integration tests
│   └── test_colab_workflow.py # Colab path/config/resume tests
├── run_tests.py               # run all tests
├── run_smoke_experiment.py    # synthetic smoke experiment
└── run_real_data.py           # real-data pipeline (laptop)
```

## Citation

> ds008861 — MEG+EEG and Structural MRI Dataset: Attended and Ignored Speech-Like Sounds.
> OpenNeuro. doi:10.18112/openneuro.ds008861.v1.0.1

## License

Code: MIT. Dataset: CC0.
