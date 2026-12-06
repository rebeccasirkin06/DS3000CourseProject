# DS3000 Course Project - Miami Housing Price Prediction

## Project Overview

This project was developed for DS3000: Introduction to Machine Learning at Western University.

The objective is to develop, evaluate, and compare machine learning models for predicting residential property sale prices in Miami using housing characteristics and location-related features.

## Final Project Notebook

The authoritative notebook for assessment is [DS3000_Project_Group02-checkpoint_WORKING.ipynb](DS3000_Project_Group02-checkpoint_WORKING.ipynb).

This notebook contains the complete project across all three stages, with final execution outputs, model comparisons, discussions, and deployment results. All other notebook versions are retained for historical reference only and are not intended for assessment.

## Dataset

The project uses the **Miami House Sale Prices** dataset from OpenML (Dataset ID: 43093).

Dataset source: https://www.openml.org/d/43093

The dataset contains 13,932 observations and 16 original input variables, including the parcel identifier. After excluding the parcel identifier, 15 predictive features are used.

The target variable is `SALE_PRC`, making this a supervised regression problem.

The dataset file, `miami2016.arff`, must be placed in the root directory of the repository. Additional dataset instructions are provided in `data/README.md`.

## Project Methodology

- Exploratory data analysis and data auditing
- Group-based training, validation, and test splitting
- Data preprocessing and feature standardization
- Simple and multiple linear regression
- Decision trees, Random Forest, and XGBoost
- Multilayer perceptron (MLP)
- Convolutional neural network (CNN)
- Hyperparameter optimization and model selection
- Principal component analysis (PCA) and K-means clustering
- Final test evaluation, robustness testing, and failure-regime analysis
- Raspberry Pi 5 deployment and computational benchmarking

## Final Model

Tuned XGBoost was selected as the final model based on validation performance.

| Metric | Validation | Final Test |
|---|---:|---:|
| RMSE (USD) | 86,103.72 | 98,289.14 |
| MAE (USD) | 41,883.76 | 47,123.79 |
| R² | 0.919 | 0.909 |

The locked final model and preprocessing artifacts are stored in `artifacts/locked_final_model/`.

## Environment Setup

The final notebook was executed using Python 3.14.5 on Windows.

Clone the repository and open its root directory in a terminal.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch JupyterLab:

```bash
python -m jupyterlab
```

## Execution Instructions

1. Ensure all required dependencies are installed.
2. Ensure `miami2016.arff` is located in the repository root.
3. Open `DS3000_Project_Group02-checkpoint_WORKING.ipynb`.
4. Restart the notebook kernel.
5. Run all cells sequentially from top to bottom.
6. Verify the final model comparison, test evaluation, and deployment checkpoint verification outputs.

All core modelling, analysis, evaluation, and figure-generation code is contained in the notebook.

Expected runtime: A few minutes on the development machine. Actual runtime may vary depending on hardware and software configuration.

Fixed random seeds are used to improve reproducibility, although neural network results and computational timings may vary across executions and hardware configurations.

## Repository Structure

- `DS3000_Project_Group02-checkpoint_WORKING.ipynb`: The authoritative final executed project notebook, containing all modelling, analysis, figures, discussions, and results.
- `requirements.txt`: Python dependencies.
- `data/README.md`: Dataset source and placement instructions.
- `artifacts/`: Model checkpoints, configurations, and experimental results.
- `inference.py`: Raspberry Pi deployment and benchmarking script.
- `final_model.npz`: Deployment checkpoint.
- `laptop_results.json`: Laptop benchmark results.
- `pi_results.json`: Raspberry Pi benchmark results.

## Team

- Rebecca Sirkin
- Gwen Llewellyn
- Nicole Ricci
- Brienne Malish

## Final Submission

The final submitted commit hash is provided alongside the repository URL in the course submission.
