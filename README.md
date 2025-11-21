# Travel Insurance Purchase Prediction – Machine Learning Project

This project builds a machine learning model to predict whether a customer is likely to purchase travel insurance based on demographic and behavioral features.

The main goal is to explore different model types, evaluate performance metrics, and understand which factors contribute most strongly to customer purchasing behaviour.

---

## 🎯 Objectives

- Load and inspect the travel insurance dataset  
- Perform exploratory data analysis (EDA)  
- Clean and prepare features for modelling  
- Select and compare machine learning algorithms  
- Evaluate models using appropriate metrics (e.g., accuracy, ROC AUC, F1-score)  
- Interpret feature importance  
- Communicate results clearly in a Jupyter Notebook  

## Dataset: Travel Insurance Prediction Data

The analysis utilizes the **Travel Insurance Prediction Data** dataset (1,987 entries, 8 features).

*   **Target Variable:** `TravelInsurance` (Binary: 0=No Purchase, 1=Purchase).
*   **Key Insight from EDA:** The decision to purchase insurance is most strongly correlated with **Ever Travelled Abroad** ($R \approx 0.43$) and **Annual Income** ($R \approx 0.40$).

## Analysis Workflow & Deliverables

The entire project workflow is contained within a dedicated Jupyter Notebook (`M3S1_travel_insurance.ipynb`).

### Jupyter Notebook Structure:

1.  **Setup & Data Load:** Imports, initial data inspection, feature definition.
2.  **Exploratory Data Analysis (EDA):** Distributions, target inspection (moderate class imbalance: 35.7% Class 1), and correlation analysis.
3.  **Statistical Inference:** Formal hypothesis testing (T-tests & Chi-square) confirming **travel history, income, and employment type** as the primary drivers.
4.  **Baseline Models:** Evaluation of Logistic Regression, Random Forest, and **CatBoost** (best baseline).
5.  **Hyperparameter Tuning:** Optimization of LR, RF, and CatBoost. **Tuned Random Forest** and **Tuned CatBoost** emerge as top performers (0.83 Accuracy).
6.  **Imbalance Handling:** Testing of **Class Weights** and **SMOTE**. Class weighting improved minority class recall most effectively.
7.  **Model Selection & Conclusions:** Final comparative analysis, curve plotting, and recommendations.

### Deliverables:

*   **Jupyter Notebook:** `M3S1_travel_insurance.ipynb` (Contains all code, analysis, and visualizations).

## Final Model Selection & Key Findings

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) |
| :--- | :--- | :--- | :--- | :--- |
| **Tuned Random Forest** | **0.83** | 0.90 | 0.60 | **0.72** |
| **Tuned CatBoost** | **0.83** | 0.88 | 0.61 | **0.72** |
| Weighted Logistic Regression | 0.72 | 0.61 | 0.65 | 0.62 |

*   **Recommended Production Model:** **Tuned Random Forest** for its strong all-around performance and highest AUC score.
*   **Top Predictors:** `EverTravelledAbroad`, `AnnualIncome`, and `FrequentFlyer`.

### 🔧 Recommendations for Future Improvement

1.  **Feature Engineering:** Introduce complex interaction features (e.g., `AnnualIncome` $\times$ `EverTravelledAbroad`).
2.  **Threshold Optimization:** Determine an optimal decision threshold (not 0.5) to maximize a specific business metric (e.g., profit per campaign).
3.  **Explore Advanced ML:** Evaluate **XGBoost** and **LightGBM**, and potentially use a **stacking ensemble** for marginal gains.

## Tools & Technologies

*   **Python 3**
*   **Pandas & NumPy**
*   **Matplotlib & Seaborn**
*   **Scikit-learn:** `Pipeline`, `ColumnTransformer`, `GridSearchCV`
*   **CatBoost**
*   **Imblearn:** `SMOTE`, `ImbPipeline`
*   **SciPy** (Statistical Tests)

## How to Use This Repository

### Prerequisites:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn catboost imblearn jupyter
```

### Reproduce the Analysis:

1.  Download the `TravelInsurancePrediction.csv` dataset.
2.  Open your terminal, navigate to the project root, and run `jupyter notebook`.
3.  Open `M3S1_travel_insurance.ipynb` and execute all cells sequentially.