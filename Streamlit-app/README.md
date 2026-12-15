# Multimodal AI for Clinical Decision Support

## Overview

Developed as part of the University of Michigan School of Information's Master of Applied Data Science (MADS) capstone, this project explores how multimodal AI can support clinical diagnosis and prognosis by combining chest X-ray (CXR) images with electronic health record (EHR) data.

This Streamlit prototype illustrates how multimodal predictions and model explainability could be integrated into a clinician-facing decision support tool. The underlying research explores tri-branch neural fusion (TNF); this public application uses simulated outputs rather than executing trained models.

## Features

- Chest X-ray visualization and structured clinical evidence.
- Simulated pneumonia classification and 48-hour in-hospital mortality predictions.
- Illustrative Grad-CAM heatmaps and SHAP feature attribution.
- Simulated imaging and EHR modality-level contributions.
- Interactive study selection and local image matching.

## Getting Started

### Prerequisites

- Python 3.11
- pip

### Installation

From the repository directory containing `app.py` and `requirements.txt`, create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead.

Install dependencies and launch the application:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Technology Stack

Python, Streamlit, Pandas, NumPy, and Pillow.

## Data Privacy and Limitations

This public demonstration uses exclusively synthetic data, including programmatically generated chest illustrations, fictional clinical measurements, simulated prediction scores, and illustrative explainability outputs.

No actual patient records, MIMIC datasets, trained model weights, or patient-level research results are included. The application does not perform live model inference. Simulated scores and explanations should not be interpreted as evidence of model performance or clinical findings.

This prototype is intended solely for educational and research demonstration purposes. It has not been clinically validated and is not intended for patient care.

## Acknowledgments

Developed as part of the Master of Applied Data Science capstone program at the University of Michigan School of Information.
