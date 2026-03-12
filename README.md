# NeuroImaging Analysis Suite for rs-fMRI Data

This repository brings together the main parts of our rs-fMRI project in one place. The project focuses on functional connectivity analysis in patient and control groups, with an emphasis on longitudinal change, dynamic connectivity, and exploratory predictive modeling.

The practical goal of the repository is not only to keep the code and notebooks organized, but also to provide a Streamlit interface so the workflow can be inspected without having to read or run everything manually from notebooks. The UI was meant to make the analysis easier to review, present, and revisit.

## Why this repository exists

This project grew across notebooks, scripts, processed datasets, and app code. The repository is structured to keep those pieces connected instead of leaving them scattered across separate folders.

There are two main use cases:

1. A coding workflow for running or modifying the analysis.
2. A non-coding workflow through the Streamlit interface for users who want to inspect the data, compare groups, and review outputs without working directly in Python.

## What the Streamlit app is for

The Streamlit app is the main interactive layer of the project.

It is intended for cases where someone wants to:

- load the project data and preview what is available
- inspect patient vs control differences in static and dynamic connectivity summaries
- look at longitudinal changes across visits
- run the baseline machine learning models and inspect their outputs
- explore feature importance, clustering, progression trends, and the experimental DAST-GCN branch
- interact with the project through a UI instead of digging through notebooks

This is the main reason the app exists: someone who is not comfortable reading code should still be able to open the repository, load data, and understand the analysis at a functional level.

## High-level workflow

The project follows this general pipeline:

1. ROI time series are collected from atlas-based regional signals.
2. Static functional connectivity (FC) matrices are computed.
3. Dynamic FC is derived using a sliding-window approach.
4. Graph-based summary features are extracted from the FC and dFC outputs.
5. Longitudinal and clinical relationships are explored.
6. Baseline ML models are used for:
   - patient vs control classification
   - clinical score prediction
7. An experimental graph-temporal deep learning branch is included through DAST/GCN-related code.

## Repository structure

### `app/`
Contains the main Streamlit application.

- `streamlit_app.py` is the main entry point for interactive use.
- If someone wants to open the project and inspect it through the UI, this is the place to start.

### `src/core/`
Contains the core project logic.

This includes code related to:

- FC and dFC handling
- graph feature extraction
- statistical analysis
- baseline machine learning
- visualization helpers
- DAST/GCN-related modules

### `scripts/`
Contains stepwise helper scripts for running individual parts of the workflow.

These are useful if the analysis needs to be run in pieces rather than through the Streamlit app.

### `data/raw/`
Contains the raw local project inputs used by the app and analysis code.

In this repository, that mainly means atlas-based ROI time-series files organized by group.

### `data/processed/`
Contains processed tables, intermediate outputs, summaries, diagnostics, and app-oriented inputs.

This is where the project starts to move from raw signals to usable analysis tables.

### `models/`
Contains saved model files used in the experimental branch.

### `notebooks/`
Contains the notebooks used during development of the project.

They were kept intentionally because they document how the analysis was built, tested, and checked over time.

### `docs/`
Contains the written project material, including the report and supporting notes.

## Main analyses included

### Static connectivity analysis
This part focuses on graph-based summaries derived from static FC matrices. It is useful for checking whether the overall network structure differs between groups.

### Dynamic connectivity analysis
This part uses sliding-window connectivity to capture temporal variation rather than only a single static matrix per scan.

### Longitudinal analysis
This part tracks how measures change across visits and how clinical measures evolve over time.

### Baseline machine learning
The repository currently includes classical baseline models such as:

- SVM for patient vs control classification
- Random Forest for clinical score prediction, especially SARA

These should be interpreted as baseline predictive models, not as final clinical decision models.

### Experimental DAST-GCN branch
This branch is the more exploratory deep learning component of the repository.

It is included because it was part of the broader project direction, especially for modeling dynamic FC sequences in a graph-temporal setting.

## What a non-coding user can do in the UI

A user who does not code should still be able to:

- open the app
- load the time-series folder and clinical file
- inspect the merged dataset
- view static and dynamic summaries
- explore longitudinal and progression plots
- review machine learning outputs
- examine feature importance and clustering
- inspect the 3D connectivity view

That was one of the main design goals of the UI.

## Recommended app workflow

For someone using the app through the UI, the practical order is:

1. Select the atlas.
2. Point the app to the base time-series folder.
3. Upload the clinical spreadsheet.
4. Run data processing.
5. Review the data preview first.
6. Move through static, dynamic, and longitudinal tabs before interpreting ML outputs.
7. Treat DAST-GCN and some advanced tabs as exploratory unless their outputs have been validated separately.

## Main input files used by the app

The app expects two main kinds of input:

1. A base folder containing atlas-based ROI time-series files.
2. A clinical spreadsheet with subject-level information.

Processed project files are also stored in the repository for analysis and comparison.

## Running the app

From the repository root:

```bash
streamlit run app/streamlit_app.py
```

Depending on which parts of the app are used, some optional packages may also be needed, including packages related to SHAP, Plotly, wavelets, PyTorch, or video handling.

## Notes on interpretation

Not every tab in the app should be treated the same way.

- Static and dynamic summaries are mainly descriptive and exploratory.
- Longitudinal outputs are useful for trend inspection.
- Baseline ML results should be read as baseline evidence, not as strong standalone proof.
- The DAST-GCN branch is experimental and should be interpreted more cautiously than the baseline analysis.

In other words, the app is meant to support exploration and presentation of the workflow, not to replace careful statistical interpretation.

## Notes on the notebooks

The notebooks are part of the project history, not just leftovers.

They capture:

- time-series extraction work
- FC and dFC construction
- edge selection
- longitudinal analysis
- validation checks
- combined modeling experiments

For that reason, they remain useful even though the repository also contains a cleaner app-oriented structure.

## Current scope and limitations

This repository is best understood as a research and analysis workspace, not a packaged production tool.

Some parts are stable and practical for review through the app, while others remain exploratory. The main value of the repository is that it keeps the raw-to-analysis-to-UI pipeline visible in one place.

## Main entry points

- `app/streamlit_app.py`
- `notebooks/GroupE_DMN.ipynb`
- `notebooks/longitudinal_modeling.ipynb`
- `notebooks/ML_Stack.ipynb`
- `docs/`

## Final note

The repository was assembled so that both kinds of users are supported:

- someone who wants to work directly with the code and notebooks
- someone who mainly wants to inspect the data and outputs through the Streamlit interface

That second use case is a core part of the project, not an afterthought.
