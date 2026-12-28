# Employee Attrition Prediction using Voting Classifier

Predicts whether an employee will leave, combining Random Forest, Gradient Boosting and XGBoost with hard, weighted soft and simple soft voting.

## Files
- `Employee_Attrition_Voting_Classifier.ipynb`: full workflow with code, outputs and diagrams
- `HR_Employee_Attrition.csv`: dataset (1,470 employees)
- `attrition_voting_model.pkl`: saved model and preprocessing

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap joblib jupyter
jupyter notebook Employee_Attrition_Voting_Classifier.ipynb
```
Choose **Run All**. In Google Colab, upload the notebook and the CSV.

## Test set results (saved outputs)
XGBoost and imbalanced-learn were not available, so a scikit-learn histogram boosting model and a built-in SMOTE function stood in. **Re-run with them installed and update this table before submitting.**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Hard voting | 0.883 | 0.864 | 0.322 | 0.469 | n/a |
| Soft voting, weighted [3, 3, 2] | 0.875 | 0.810 | 0.288 | 0.425 | 0.811 |
| Soft voting, simple | 0.875 | 0.810 | 0.288 | 0.425 | 0.811 |
| Simple soft, threshold 0.19 | 0.848 | 0.525 | 0.542 | 0.533 | 0.811 |

## Findings
- At the default threshold, hard voting had the best F1.
- The weighted and simple soft voting results matched.
- Lowering the threshold to 0.19 found many more leavers (recall 0.542), with more false alarms.
- The saved model uses simple soft voting with the 0.19 threshold.

## Limitations
- Only 59 leavers are in the test set, so small differences are not meaningful.
- Age, gender and marital status are sensitive. Check for bias before real use.
