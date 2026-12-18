# Student Academic Risk Prediction

A machine learning project that identifies students who may
be at risk of academic failure using academic and educational
information.

Developed for the Machine Learning Lab, BS Artificial
Intelligence, DHA Suffa University.

## Dataset

- Source: UCI Machine Learning Repository
- Dataset: Student Performance — Mathematics
- Records: 395
- Original attributes: 33
- Problem type: Binary Classification

Dataset: https://archive.ics.uci.edu/dataset/320/student+performance

## Prediction Experiments

- Early Prediction: Uses seven features without current examination grades.
- Mid-year Prediction: Uses nine features, including G1 and G2.

A student is classified as high risk when their final grade
(G3) is below 10 out of 20.

## Machine Learning Algorithms

- Logistic Regression
- Decision Tree
- Random Forest

## Methodology

1. Dataset exploration and data quality assessment
2. Exploratory data analysis
3. Feature selection and target creation
4. Stratified train/test splitting
5. Categorical encoding and feature scaling
6. Model training and evaluation
7. Stratified 5-fold cross-validation
8. Hyperparameter tuning using GridSearchCV
9. Final model selection and serialization
10. Streamlit application development

## Final Model Performance

Decision Tree was selected for both experiments.

| Metric | Early Prediction | Mid-year Prediction |
|---|---:|---:|
| Accuracy | 72.15% | 89.87% |
| Precision | 57.69% | 82.14% |
| Recall | 57.69% | 88.46% |
| F1-Score | 57.69% | 85.19% |
| ROC-AUC | 0.6760 | 0.9612 |

## Application Features

- Dataset overview
- Interactive academic risk prediction
- Early and mid-year prediction modes
- Academic support suggestions
- Exploratory data visualizations
- Model performance comparisons
- Confusion matrices
- Hyperparameter tuning results

## Technology Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the Application

```powershell
python -m streamlit run app.py
```

Open the application at:

http://localhost:8501

## Limitations

- Small dataset from Portuguese secondary schools.
- Limited early prediction performance.
- Model probabilities are not independently calibrated.
- Evaluation is internal and exploratory.
- External validation and fairness assessment are required.

## Intended Use

This project is an educational research prototype intended
to demonstrate machine learning and academic support
applications.

It should not be used for automated educational decisions.

## Dataset Attribution

- Author: Paulo Cortez (2008)
- Dataset: Student Performance
- Source: UCI Machine Learning Repository
- DOI: https://doi.org/10.24432/C5TG7T
- Dataset License: CC BY 4.0
- License URL: https://creativecommons.org/licenses/by/4.0/

The dataset is used for academic research, preprocessing,
feature engineering, and machine learning model development.