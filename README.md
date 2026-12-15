# Multimodal Clinical Prediction

University of Michigan | Master of Applied Data Science (MADS) Capstone Project

## Project Overview

This project investigates the effectiveness of combining chest
radiographs and structured electronic health record (EHR) data
for clinical diagnosis and prognosis.

We compare unimodal and multimodal machine learning architectures
to evaluate whether combining complementary clinical data sources
improves predictive performance relative to individual modalities.

The project also incorporates explainable artificial intelligence
methods to investigate the contributions of imaging and
structured clinical features to model predictions.

## Prediction Tasks

The project investigates clinical prediction tasks:

| Task | Category | Outcome |
|---|---|---|
| Pneumonia | Diagnosis | Binary classification |
| 48-hour mortality | Prognosis | Binary classification |
| Pneumothorax | Diagnosis | Binary classification |

## Model Architectures

Five model architectures are investigated:

1. **EHR-only:** Machine learning models using structured clinical
   features, including XGBoost.
2. **Image-only:** ResNet-based convolutional neural networks
   using chest radiographs.
3. **Early fusion:** Integration of imaging representations and
   structured clinical features before final prediction.
4. **Late fusion:** Integration of predictions from independently
   trained unimodal models.
5. **Tri-branch fusion:** A neural architecture incorporating
   modality-specific and joint multimodal representations.

The project includes multiple experimental iterations examining
original and expanded EHR feature sets, missingness handling,
regularization, and multimodal integration.

## Data Sources

This project uses credentialed datasets available through PhysioNet:

- [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/)
- [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)

MIMIC-IV provides structured clinical information, including
hospital admissions and laboratory measurements.

MIMIC-CXR-JPG provides chest radiographs and associated metadata,
including structured radiographic labels.

### Data Access

The datasets are not distributed with this repository.

Researchers must independently obtain the required PhysioNet
credentials, complete applicable training, and accept the
relevant data use agreements.

All data processing and model training for this project are
performed using authorized University of Michigan research
computing infrastructure.

Raw data, patient-level derived datasets, individual predictions,
image embeddings, trained model artifacts, and patient-specific
explainability outputs are excluded from this repository.

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── environment.yml
├── requirements-frozen.txt
├── fairness_analysis/
│   └── fairness/
|   └── jobs/
|   └── race_mappings/
├── pipeline/
│   └── v1/
│   └── v2/
├── tests/
├── visuals/
├── Streamlit-app/

```

The repository preserves the current research directory structure
to maintain compatibility with existing experiment scripts.

## Experimental Workflow

The general experimental workflow consists of:

1. Obtain authorized access to the source datasets.
2. Link chest radiograph studies to relevant hospital admissions.
3. Construct task-specific labels and clinical feature sets.
4. Prepare patient-level training and evaluation partitions.
5. Train unimodal baseline models.
6. Train multimodal fusion models.
7. Evaluate predictive performance.
8. Generate model interpretation and explainability outputs.

![Pipeline](visuals/pipeline.png)

The repository includes Python scripts for these stages and
SLURM job scripts for execution on a high-performance computing
cluster.

### Experimental Versions

The repository retains multiple experimental pipelines:

Both V1 and V2 implementations are retained to document the
development of the experimental methodology and support
comparisons between feature configurations.

These pipelines represent different stages of the research.
Their specific cohort definitions, data partitions, and feature
configurations should be reviewed before comparing results
across experimental versions.

## Environment Setup

The experimental environment uses Python 3.11.

Create the base Conda environment:

```bash
conda env create -f environment.yml
conda activate multimodal-clinical-prediction
```

Install PyTorch and torchvision using the installation
instructions appropriate for the target computing environment:

https://pytorch.org/get-started/locally/

The existing GPU experiments use:

- PyTorch 2.14.1+cu126
- torchvision 0.29.1+cu126
- CUDA 12.6 build

The `requirements-frozen.txt` file records installed Python
package versions from the experimental environment.

The environment specification has not yet been independently
validated on a clean computing environment.

### Environment and Dependency Files
The repository provides three complementary environment specification files:
| File | Purpose | 
|---|---|
| environment.yml | Base Conda environment configuration for setting up the research environment. |
| requirements.txt | Version-pinned direct Python dependencies required by the research pipeline, excluding hardware-specific PyTorch installations. |
| requirements-frozen.txt | Complete record of installed Python package versions from the final experimental environment, including transitive dependencies and GPU-related packages. |


## Computing Infrastructure

The project uses University of Michigan Advanced Research
Computing resources:

- Great Lakes High Performance Computing Cluster
- Turbo Research Storage
- SLURM workload management
- GPU-accelerated model training

The existing scripts are configured for the team's Great Lakes
and Turbo environment. Researchers reproducing the experiments
on other infrastructure will need to adjust filesystem paths,
environment locations, SLURM accounts, and resource allocations.

The repository is a code-only snapshot. It does not include the
underlying research storage or generated experimental artifacts.

## Running Experiments

The SLURM scripts in each pipeline's `jobs/` directory provide
the commands and computing resource configurations used for
data preparation, model training, and evaluation.

Jobs should be executed from their corresponding experimental
working directories after configuring authorized data access
and the required Python environment.

The general execution order is:

1. Data preparation and feature extraction
2. EHR-only and image-only model training
3. Early, late, and tri-branch fusion model training
4. Model evaluation
5. Explainability analysis

Some fusion and evaluation jobs depend on artifacts generated
by earlier training jobs.

Detailed execution instructions and dependency chains will be
expanded as the experimental pipelines are finalized.

## Model Evaluation

Model performance is evaluated using classification metrics,
including:

- Area under the receiver operating characteristic curve (AUROC)
- Area under the precision-recall curve (AUPRC)

The project also investigates calibration and additional
evaluation measures where applicable.

Patient-level separation is used to mitigate information leakage
between training and evaluation partitions. Specific split
strategies vary across experimental iterations and should be
documented when reporting results.

## Explainability

The project incorporates two complementary explainability
methods:

- **SHAP (SHapley Additive exPlanations):** Used to investigate
  the contributions of structured clinical features.
- **Grad-CAM (Gradient-weighted Class Activation Mapping):**
  Used to visualize image regions contributing to model
  predictions.

Scripts for generating these explanations are included.
Patient-specific explanation artifacts are not distributed
with the repository.

## Fairness Analysis

The project includes a post-hoc, exploratory fairness analysis across demographics groups to inform future work.

### Racial and Ethnic Fairness
Scripts in the fairness analysis folder use MIMIC-IV admissions records, study-level parquets, and OOF predictions
to merge patients with racial groups and compare evaluation metrics between white, black, Asian, and Hispanic/Latino patients.

Run in this order:

- race_mapping.py
- evaluate_fairness.py
- plot_fairness_evaluation.py

Current results run on Version 2 models from 12/10/2026.

### Age and Recorded Sex Fairness
The evaluate_age_sex.py script evaluates demographic subgroup performance across all five model architectures and both experimental pipeline versions.

The analysis supports pneumonia classification, pneumothorax classification, and 48-hour mortality prediction using development-cohort OOF predictions and held-out test predictions.

Generated outputs include:
-Demographic subgroup cohort characteristics and outcome prevalence.
-Subgroup-level predictive performance metrics.
=Patient-level bootstrap confidence intervals.
-Maximum performance gaps across demographic groups.
-Comparisons between experimental pipeline versions.
-Subgroup performance visualizations.

Corresponding SLURM job configurations are provided in fairness_analysis/jobs/.

## Clinician-Facing Application

This Streamlit prototype illustrates how multimodal predictions and model explainability could be integrated into a clinician-facing decision support tool. 
The underlying research explores tri-branch neural fusion (TNF); this public application uses simulated outputs rather than executing trained models.

## Data Privacy and Responsible Use

This repository is intended to contain source code,
documentation, and environment configuration files only.

Restricted research data must remain within authorized
computing and storage environments.

The models are developed for academic research and are not
validated or intended for clinical decision-making.

## Version History

**Version 1** Uploaded on 12/5/2026 `pipeline/v1`

- Initial pipeline submission, with 43 initial EHR features, and three outcomes (pneumonia, pneumothorax, and 48 hour mortality).

**Version 2** Uploaded on 12/6/2026 `pipeline/v2`
- Expanded EHR features from 43 to 176. Includes lab measurement summaries and ICU vital signs.

**Final Repository Consolidation** Uploaded on 12/14/2026
-Organized original and expanded experimental pipelines.
-Consolidated shared evaluation and environment configuration scripts.
-Removed redundant experimental scripts.


## Project Status

This project is under active development as part of the
University of Michigan Master of Applied Data Science
capstone program.

Experimental configurations, documentation, evaluation
procedures, and repository organization may change as the
project progresses.
