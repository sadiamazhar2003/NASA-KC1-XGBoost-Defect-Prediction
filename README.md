# NASA-KC1-XGBoost-Defect-Prediction

**Software Defect Prediction using NASA KC1 Dataset and XGBoost Machine Learning**

## Project Overview

This project focuses on software defect prediction using the NASA KC1 software metrics dataset and the XGBoost machine learning algorithm. The main objective is to identify software modules that are likely to contain defects by analyzing their software metrics.

The project investigates the impact of class imbalance, compares different XGBoost configurations, and uses explainability techniques to understand the model's predictions.

## Objectives

- Analyze the NASA KC1 software metrics dataset.
- Perform data preprocessing and exploratory data analysis.
- Develop a baseline XGBoost model.
- Apply class weighting to handle class imbalance.
- Tune XGBoost hyperparameters.
- Compare model performance using evaluation metrics.
- Interpret model predictions using SHAP.

## Dataset

- **Dataset:** NASA KC1
- **Source:** OpenML
- **OpenML Dataset ID:** 1067
- **Total Instances:** 2,109
- **Features:** 21
- **Target Variable:** `defects`
- **Defect Class:** True
- **Non-defect Class:** False

The dataset contains software metrics used to predict whether a software module contains defects.

## Methodology

The project follows these major steps:

1. Dataset loading and inspection.
2. Data cleaning and preprocessing.
3. Duplicate analysis.
4. Group-aware train, validation, and test splitting.
5. Baseline XGBoost model training.
6. Class imbalance handling using `scale_pos_weight`.
7. Hyperparameter tuning.
8. Model evaluation and comparison.
9. Feature importance analysis.
10. SHAP-based model explainability.

## Models

Three XGBoost configurations were evaluated:

- **Baseline XGBoost:** Default project baseline configuration.
- **Weighted XGBoost:** Uses class weighting to improve defect detection.
- **Tuned Weighted XGBoost:** Uses class weighting with tuned hyperparameters.

Best tuned hyperparameters:

- `n_estimators = 100`
- `max_depth = 3`
- `learning_rate = 0.05`

## Final Model Results

The following results were obtained on the held-out test set using the same test split for all three models.

| Metric | Baseline | Weighted | Tuned Weighted |
|---|---:|---:|---:|
| Accuracy | 0.8977 | 0.7500 | 0.7348 |
| Precision | 0.6000 | 0.2597 | 0.2588 |
| Recall | 0.2069 | 0.6897 | 0.7586 |
| F1-Score | 0.3077 | 0.3774 | 0.3860 |
| ROC-AUC | 0.8492 | 0.8270 | 0.8518 |

The Tuned Weighted XGBoost model achieved the highest recall, F1-score, and ROC-AUC among the three evaluated models. It detected more defective modules, although this came with an increase in false-positive predictions.

## Evaluation and Visualizations

The project includes:

- XGBoost convergence graph
- ROC curve
- Precision-Recall curve
- Confusion matrix heatmaps
- SHAP summary plot
- SHAP feature importance plot
- Training and validation log-loss records

These visualizations help evaluate model performance and understand its behavior.

## Tools and Technologies

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- SHAP
- OpenML

## Repository Contents

- `NASA_KC1_XGBoost_Project (5).ipynb` — Main project notebook.
- `README.md` — Project documentation.

Additional result graphs and CSV files are generated during notebook execution.

## How to Run

1. Open the notebook using Google Colab.
2. Install or import the required Python libraries.
3. Load the NASA KC1 dataset from OpenML.
4. Run the notebook cells in sequence.
5. Review the model comparison results and generated visualizations.

## Conclusion

This project demonstrates how XGBoost can be applied to software defect prediction using the NASA KC1 dataset. The experiments show that class weighting can improve the detection of defective software modules. The tuned weighted model achieved the highest recall and F1-score among the evaluated models, making it useful when identifying more potentially defective modules is an important objective.

## Author

**Sadia**  
University of Gujrat  
Roll Number: 23014198-071
