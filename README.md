# Feature Engineering, Model Optimization & Performance Comparison (Maincrafts AI & ML Task 2)

## Goal
Improve the Task 1 house price model by scaling the features, training several regression models, comparing them with RMSE and R², and selecting the best model with a data-based justification.

## Dataset
California Housing dataset, loaded with `sklearn.datasets.fetch_california_housing`. 20,640 districts, 8 numeric features. Target `HousePrice` = median house value in units of USD 100,000. No download is needed because the notebook fetches the data itself.

## Files
| File | What it is |
|---|---|
| `AI_ML_Task2_Model_Comparison.ipynb` | Notebook: data loading, scaling, train/test split, three models, comparison, charts |
| `AI_ML_Task2_Report.pdf` | 2-page report: methodology, results, conclusions |
| `model_comparison.csv` | Model performance comparison table |
| `best_model.joblib` | Saved best model (Decision Tree) together with the fitted scaler |

## How to run
1. Open the notebook in Google Colab (**File → Upload notebook**) or Jupyter.
2. Choose **Runtime → Run all**.

Libraries: pandas, numpy, matplotlib, scikit-learn, joblib (all preinstalled in Colab).

## Method
- 80/20 train/test split with `random_state=42`
- `StandardScaler` fitted on the training data only, then applied to the test data
- Models: Linear Regression (baseline), Ridge Regression (`alpha=1.0`), Decision Tree Regressor (`max_depth=5`)

## Results (test set)
| Model | RMSE | R² | MAE |
|---|---|---|---|
| **Decision Tree (max_depth=5)** | **0.7242** | **0.5997** | **0.5223** |
| Linear Regression | 0.7456 | 0.5758 | 0.5332 |
| Ridge Regression (alpha=1.0) | 0.7456 | 0.5758 | 0.5332 |

**Selected model: Decision Tree (max_depth=5).** It has the lowest RMSE (about USD 72,400) and the highest R², and its training and test scores are close (R² 0.638 vs 0.600), so it is not overfitting.

## Next steps
- Tune `max_depth` with cross-validation (the depth check in the notebook suggests about 8–10).
- Try ensemble models such as Random Forest or Gradient Boosting.
