# BrainTumor AI

A research workspace for brain MRI segmentation, 3D visualization, exploratory classification, uncertainty analysis, and SURE-3D segmentation-reliability experiments.

> **Research prototype only.** This project is not a medical device and must not be used for diagnosis, treatment decisions, or patient care.

## Project capabilities

### MRI segmentation and 3D visualization

- Four-modality MRI workflow: FLAIR, T1w, T1ce, and T2w.
- 2D U-Net, small 3D U-Net, and nnU-Net inference adapters.
- Interactive slice viewing and 3D tumor-region surface visualization.
- Optional reference-mask comparison and export of segmentation masks and analysis reports.
- Physical-space measurements using image geometry.

The application expects inputs to satisfy the selected model's preprocessing and alignment requirements. It does not automatically register or skull-strip arbitrary scans.

### Tumor-presence classification

- Separate experimental T1/T2 classification workflow.
- Checkpoint and preprocessing compatibility checks.
- Temperature-scaled model scores where a fitted classifier checkpoint is available.

Classification scores are not guaranteed to be calibrated probabilities and are not diagnoses. Segmentation output must not be interpreted as a tumor/no-tumor diagnosis.

### Explanation AI

- Optional local Ollama-powered explanation assistant.
- Case-context-constrained responses and medical-safety guardrails.
- Default configured model: `qwen3:8b`.

The language model explains available research outputs; it does not independently validate model predictions or provide clinical advice.

### SURE-3D reliability research

SURE-3D is an experimental framework for estimating the absolute volume-measurement error of predicted whole tumor (WT), tumor core (TC), and enhancing tumor (ET) regions.

The research workflow includes:

- Five-fold patient-level out-of-fold (OOF) 3D segmentation predictions.
- Predictive-entropy and Monte Carlo mutual-information feature extraction.
- Geometric segmentation features, including volume, connected components, and boundary statistics.
- Reference-mask-derived WT/TC/ET absolute volume-error targets, generated separately from inference.
- Ridge and Random Forest error-regression baselines.
- Risk-versus-coverage analysis and bootstrap model comparisons.
- A post-hoc calibration experiment using isotonic regression and split-conformal error intervals.

**What SURE-3D does not establish:** voxel-wise probability calibration, diagnostic confidence, clinical safety, or guaranteed performance on new hospitals. Its error estimates and intervals are research outputs that require independent validation.

## Repository layout

```text
app/                    Streamlit application and inference/reliability modules
explanation_ai/         Local LLM explanation engine
research_suite/         3D training, OOF, evaluation, and SURE-3D research scripts
experiments/            Supporting experiments and audits
docs/                   Dataset, model, reproduction, and results documentation
tests/                  Automated tests
START_APP.bat           Windows application launcher
configure_windows.py    Windows configuration helper
requirements.txt        Python dependency pins
```

Some research inputs and outputs are intentionally not included in Git. MRI datasets, patient manifests, trained checkpoints, OOF volumes, and generated feature/target tables must be supplied from the authorized local research environment.

## Quick start (Windows)

1. Clone or extract the repository.
2. Open Command Prompt in the repository directory.
3. Create or activate the Python environment used by the project.
4. Install the dependencies appropriate to that environment.
5. Start the application:

```cmd
START_APP.bat
```

Use the existing project environment and model checkpoints where available. PyTorch must be installed with a build compatible with the machine's CUDA setup. nnU-Net has its own dependency and environment requirements; install and configure it separately when using the nnU-Net workflow.

### Command-line configuration

The repository also includes a configuration entry point:

```bash
python launch.py configure --project "C:\\path\\to\\BrainTumor_AI_Stage2" --classifier "C:\\path\\to\\BTC_IXI_Training\\results"
python launch.py check
python launch.py start
```

Use paths that exist on your own machine. The classifier path is optional when the classifier workflow is not being used.

## SURE-3D calibration experiment

The calibration script is:

`research_suite/calibrate_sure3d.py`

It expects these previously generated development-partition files:

```text
research_suite/
  features/
    sure3d_oof_features.csv
  targets/
    sure3d_volume_error_targets.csv
```

Run it from the repository root:

```cmd
python research_suite\\calibrate_sure3d.py
```

The script writes a new `research_suite/calibration_results/` directory containing:

- `calibration_metrics.csv` — raw and isotonic-calibrated error-regression metrics, plus interval evaluation.
- `calibrated_test_predictions.csv` — held-out test predictions and nominal 90% conformal intervals.
- `test_calibration_bins.csv` — grouped predicted-versus-observed error summaries.
- `conformal_interval_summary.csv` — interval width and observed test coverage.
- `manifest.json` — split patient IDs, input hashes, methods, and limitations.

The script refuses to overwrite an existing results directory. Preserve prior outputs before rerunning an experiment.

### Calibration interpretation and limitations

- The target is **absolute volume error in millilitres**, not segmentation Dice and not a voxel probability.
- Isotonic regression is fitted on a calibration partition; it can improve one region and worsen another. Compare the reported test metrics separately for WT, TC, and ET.
- Split-conformal intervals are evaluated on a held-out test partition. Their nominal coverage relies on exchangeability and may not persist under site or distribution shift.
- The current experiment uses features derived from existing five-fold OOF segmentations. Since upstream segmentation training cohorts overlap across cases, this is not a fully nested end-to-end validation.
- The calibration experiment does not access the repository's validation or internal-test partition for fitting. Its development results are not external validation or clinical evidence.

## Reported results

The following are previously reported results documented by the project; they are not recomputed by installing or launching this repository.

| Segmentation model | Evaluation context | WT Dice | TC Dice | ET Dice |
|---|---|---:|---:|---:|
| nnU-Net 3D | 73 validation cases | 90.83% | 83.41% | 76.76% |
| 2D U-Net | 73 internal-test cases | 90.78% | 81.36% | 75.58% |
| Small 3D U-Net | 73 validation cases | 82.38% | 66.86% | 65.12% |

These evaluation contexts and checkpoint-selection procedures differ; do not treat the rows as a controlled head-to-head comparison.

The previously reported BTC + IXI classifier baseline used 36 BTC development participants (25 tumor and 11 healthy): 75.00% accuracy, 59.09% balanced accuracy, 100% sensitivity, and 18.18% specificity. This small development result is not evidence of generalizable diagnostic performance.

See [docs/RESULTS.md](docs/RESULTS.md) for additional context and limitations.

## Data, privacy, and reproducibility

- MRI data, patient-level manifests, model checkpoints, cached arrays, and many generated research artifacts are not distributed in this repository.
- Use datasets only under their applicable access, consent, and licensing terms.
- Keep identifiable health information and private patient data out of public Git repositories.
- Preserve experiment manifests, split definitions, checkpoint hashes, preprocessing parameters, and random seeds when reporting results.
- Never tune a model or calibration rule on the final held-out test cohort.

## License

The source code is released under the [MIT License](LICENSE), unless a file or third-party component states otherwise. Dataset and third-party model terms remain separate.

## Disclaimer

This project is intended for research and education. It is not validated for clinical use and must not be used to diagnose disease, determine treatment, or make patient-care decisions.
