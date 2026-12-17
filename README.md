# Software Defect Prediction using NASA KC1 Dataset and XGBoost

## Project Overview

This project focuses on predicting software defects using the NASA KC1 software metrics dataset and the XGBoost machine learning algorithm.

The main objective is to identify potentially defective software modules and evaluate different model configurations using performance metrics such as Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

The project also investigates class imbalance, class weighting, hyperparameter tuning, threshold optimization, feature importance, and model interpretability using SHAP.

## Student Information

- **Student Name:** Sadia
- **Roll Number:** 23014198-071
- **University:** University of Gujrat (UOG)
- **Project:** Software Defect Prediction
- **Dataset:** NASA KC1
- **Algorithm:** XGBoost

## Dataset Description

The NASA KC1 dataset is obtained from OpenML.

- **Dataset ID:** 1067
- **Total Instances:** 2,109
- **Features:** 21
- **Target Variable:** `defects`
- **Non-defective Modules:** 1,783
- **Defective Modules:** 326
- **Missing Values:** None

The dataset contains software metrics that help predict whether a software module is defective or non-defective.

## Project Objectives

1. Analyze the NASA KC1 dataset.
2. Identify class imbalance and duplicate records.
3. Develop an XGBoost classification model.
4. Compare baseline and class-weighted models.
5. Perform hyperparameter tuning.
6. Evaluate performance using multiple classification metrics.
7. Optimize the classification threshold using validation data.
8. Analyze feature importance and model predictions.
9. Examine model errors and limitations.

## Methodology

The project follows these major steps:

1. Dataset loading and exploration.
2. Data preprocessing and duplicate analysis.
3. Group-aware training, validation, and test splitting.
4. Baseline XGBoost model training.
5. Class-weighted XGBoost training.
6. Hyperparameter tuning.
7. Model evaluation.
8. Feature importance and SHAP analysis.
9. Threshold tuning using validation data.
10. Final evaluation on the held-out test set.

A fixed random seed of **42** is used for reproducibility.

## Model Performance

The following table presents the final held-out test results for the three trained model configurations.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline XGBoost | 89.77% | 60.00% | 20.69% | 30.77% | 84.92% |
| Weighted XGBoost | 75.00% | 25.97% | 68.97% | 37.74% | 82.70% |
| Tuned Weighted XGBoost | 73.48% | 25.88% | 75.86% | 38.60% | 85.18% |

### Selected Model

The Tuned Weighted XGBoost model was selected because it achieved the highest Recall, F1-Score, and ROC-AUC among the three evaluated models.

Although its overall accuracy is lower than the baseline, it identifies a larger proportion of defective software modules.

## Threshold Optimization Experiment

An additional experiment was conducted to investigate whether changing the classification threshold could improve the balance between Precision and Recall.

The original tuned weighted model was preserved, and different thresholds were evaluated using validation data.

### Validation Results

| Threshold | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| 0.30 | 27.78% | 96.77% | 43.17% |
| 0.40 | 30.95% | 83.87% | 45.22% |
| 0.50 | 37.50% | 77.42% | 50.53% |
| 0.60 | 48.78% | 64.52% | 55.56% |
| 0.70 | 63.64% | 45.16% | 52.83% |

The threshold of **0.60** achieved the highest validation F1-Score among the evaluated thresholds and was selected for final test evaluation.

### Final Test Comparison: Threshold 0.50 vs 0.60

| Metric | Threshold 0.50 | Threshold 0.60 |
|---|---:|---:|
| Accuracy | 73.48% | 79.92% |
| Precision | 25.88% | 29.31% |
| Recall | 75.86% | 58.62% |
| F1-Score | 38.60% | 39.08% |
| ROC-AUC | 85.18% | 85.18% |
| False Positives | 63 | 41 |
| False Negatives | 7 | 12 |

### Threshold Experiment Discussion

The threshold of 0.60 improved Accuracy, Precision, and F1-Score while reducing False Positives from 63 to 41.

However, Recall decreased from 75.86% to 58.62%, meaning that more defective modules were missed.

The ROC-AUC remained unchanged because the underlying trained model and its predicted probabilities were not modified. Only the classification threshold was changed.

This experiment demonstrates the trade-off between identifying defective modules and reducing false alarms.

## Ablation Study

The effect of class weighting was also investigated using validation data.

| Configuration | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Without Class Weight | 84.91% | 45.45% | 16.13% | 23.81% |
| With Class Weight | 74.06% | 32.86% | 74.19% | 45.54% |

Class weighting substantially improved Recall and F1-Score, although Accuracy and Precision decreased.

## Error Analysis

The final tuned weighted model at threshold 0.50 produced the following confusion matrix on the held-out test set:

```text
[[172  63]
 [  7  22]]
```

- True Negatives: 172
- False Positives: 63
- False Negatives: 7
- True Positives: 22

This indicates that the model successfully identified 22 defective modules while missing 7 defective modules.

## Visualizations and Diagnostics

The project includes several visual analyses:

- XGBoost convergence graph.
- ROC curve.
- Precision-Recall curve.
- Confusion matrix heatmaps.
- SHAP summary plot.
- SHAP feature importance plot.
- Feature importance analysis.

These visualizations support the evaluation and interpretation of the model.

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
- GitHub

## Repository Contents

The repository contains project implementation and supporting results, including:

- Jupyter Notebook containing the implementation and experiments.
- README documentation.
- Requirements file.
- Project result visualizations and CSV files.
- Threshold comparison results.
- Supporting experiment outputs.

### Threshold Comparison File

`NASA_KC1_Threshold_Comparison.csv`

This file contains the comparison of the original and threshold-adjusted model results.

## How to Run the Project

1. Clone or download this repository.
2. Open the Jupyter Notebook in Google Colab.
3. Install the required dependencies if needed.
4. Run the notebook cells in order.
5. Review the model evaluation results and visualizations.

## Limitations

- The project uses a single software defect dataset.
- The dataset contains imbalanced target classes.
- The model produces false positive predictions.
- Threshold optimization involves a trade-off between Precision and Recall.
- Results on NASA KC1 may not generalize to other software projects.

## Future Work

Future improvements may include:

- Evaluating additional software defect datasets.
- Reducing false positive predictions.
- Exploring other class imbalance handling techniques.
- Testing additional machine learning algorithms.
- Improving model generalization.
- Further optimizing the balance between Precision and Recall.

## Conclusion

This project demonstrates the use of XGBoost for software defect prediction using the NASA KC1 dataset.

The experiments show that class weighting improves defect detection, while threshold optimization provides another way to balance model performance.

The tuned weighted model at threshold 0.50 achieved a Recall of 75.86%, while the threshold 0.60 experiment improved test Accuracy to 79.92% and reduced false positives.

These findings demonstrate the importance of evaluating software defect prediction models using multiple performance metrics rather than relying on Accuracy alone.

## References

1. NASA KC1 Dataset, OpenML Dataset ID 1067.
2. Chen, T., and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
3. Mustaqeem, M., Siddiqui, T., and Mustajab, S. (2025). A hybrid-ensemble model for software defect prediction for balanced and imbalanced datasets using AI-based techniques with feature preservation: SMERKP-XGB. *Journal of Software: Evolution and Process*, 37(1), e2731. https://doi.org/10.1002/smr.2731

---

**Project developed by:** Sadia  
**University:** University of Gujrat
