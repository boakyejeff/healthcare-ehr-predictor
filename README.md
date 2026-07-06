# Healthcare EHR Readmission Predictor

Clinical risk modeling project for 30-day hospital readmission prediction using synthetic electronic health record data. It combines healthcare feature engineering, model comparison, calibration, and interpretability checks.

## Why This Project

Healthcare AI needs more than raw accuracy. This repo focuses on the pieces that make clinical models reviewable: calibration, threshold behavior, feature importance, and transparent evaluation across multiple model families.

## Highlights

- Synthetic EHR records with demographics, diagnoses, labs, medications, and visit history.
- Comorbidity, medication burden, utilization, and lab-derived features.
- Logistic Regression, Random Forest, XGBoost, and PyTorch neural network baselines.
- SMOTE and non-SMOTE comparisons for class imbalance.
- AUROC, F1, Brier score, calibration curves, threshold plots, and feature importance.

## Results

| Model | AUROC | F1 | Brier Score |
|---|---:|---:|---:|
| Logistic Regression (No SMOTE) | 0.592 | 0.338 | 0.239 |
| Random Forest (No SMOTE) | 0.588 | 0.280 | 0.240 |
| XGBoost (No SMOTE) | 0.551 | 0.453 | 0.254 |
| Neural Network (SMOTE) | 0.581 | 0.523 | 0.247 |

![ROC curves](plots/roc_curves.png)
![Calibration curves](plots/calibration_curves.png)
![SHAP-style importance](plots/shap_importance.png)

## Run Locally

```bash
pip install -r requirements.txt
python generate_ehr.py
python train_readmission.py
python evaluate_clinical.py
```

## Notes

The dataset is synthetic and intentionally local-first. Generated data and trained model binaries are ignored, while lightweight evaluation plots are included.

## Author

Jeffrey Appiagyei  
PhD Candidate, Data Science and Informatics  
GitHub: [boakyejeff](https://github.com/boakyejeff)
