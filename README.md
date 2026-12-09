BrainTumor AIA local MRI research workspace for 2D/3D brain tumor segmentation, interactive 3D visualization, and exploratory T1 classification.Research prototype only — not a diagnostic or clinical system.Features
MRI Segmentation & 3D Viewer
Supports four-channel MRI (FLAIR, T1w, T1-contrast, T2w)
2D U-Net, small 3D U-Net, and nnU-Net 3D inference
Interactive 3D visualization with rotation, zoom, and region controls
Optional reference mask comparison
Exportable reports and segmentation masks

T1 Classification
Uses existing trained checkpoints
Includes fold membership and preprocessing checks
Scores are not calibrated disease probabilities

Explanation AI (Local LLM)
Local Ollama-powered assistant that explains analysis results
Chat interface constrained to the current case context
Strong medical safety guardrails (no diagnosis, grading, or prognosis)
Default model: qwen3:8b

Experiment & Results Tools
Model connection checks
Aggregate experiment comparisons

Quick StartPrerequisites
Windows (primary tested platform)
Existing trained project folder containing research_suite and runs
Optional: original BTC_IXI_Training/results folder for the classifier
Separate virtual environments (.venv for main app, .venv_nnunet for nnU-Net)
Launch
Clone or extract this repository into a new folder.
Keep your original project, virtual environments, model checkpoints, and datasets in their original locations.
Double-click START_APP.bat.
On first launch you will be asked to select:
The inner project folder (containing research_suite and runs)
Optionally the classifier results folder
The app opens at: localhostAlternative (Command Line)Bashpython launch.py configure --project "C:\path\to\BrainTumor_AI_Stage2" --classifier "C:\path\to\BTC_IXI_Training\results"
python launch.py check
python launch.py startReported Performance
































Segmentation ModelEvaluation ContextWhole Tumor DiceTumor Core DiceEnhancing Tumor DicennU-Net 3D73 validation cases90.83%83.41%76.76%2D U-Net73 internal-test cases90.78%81.36%75.58%Small 3D U-Net73 validation cases82.38%66.86%65.12%Classification baseline (BTC + IXI):
75.00% BTC accuracy
59.09% balanced accuracy
100% sensitivity
18.18% specificity
(on 36 development participants — 25 tumor, 11 healthy)
These figures come from prior reports and are not recomputed by this repository build.

See docs/RESULTS.md [blocked] for full context and limitations.Repository LayoutTextapp/                  Streamlit app, viewers, and inference adapters
explanation_ai/       Local LLM explanation engine (Ollama)
research_suite/       Original training & evaluation source
experiments/          Comparison, audit, and benchmark scripts
docs/                 Results, model requirements, datasets, reproduction notes
tests/                Synthetic contract and packaging tests
launch.py             Configuration / check / start entry point
START_APP.bat         Windows launcherImportant Notes
No automatic model download or training occurs on launch.
MRI data, patient manifests, checkpoints, and cached arrays are not distributed.
This repository cannot produce trained predictions without your local weights and configuration.
The app does not perform image registration. Inputs must already match the model’s expected preprocessing and alignment.
For MSD-style scans the expected modality order is: FLAIR → T1w → contrast-enhanced T1 → T2w.
Reference mask labels: 0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumor.
DependenciesUse your existing working environments.

requirements.txt records the research environment package pins.

PyTorch (with the appropriate CUDA version) and nnunetv2 must be installed separately in their respective environments.LicenseSource code is released under the MIT License.

Dataset and third-party model terms remain separate.DisclaimerThis is a research and educational tool only.

It must not be used for clinical diagnosis, treatment decisions, or patient care.
