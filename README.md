# Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) | Major Project**

A machine learning project that predicts whether a water sample is **potable (1)** or **non-potable (0)** from nine chemical and physical measurements. It covers the full workflow: data inspection, cleaning, visualization, leakage-free preprocessing with pipelines, model training, evaluation, sample prediction and model saving.

> **Disclaimer:** This project is for learning only. The model gives a rough estimate and must **not** be used to decide whether water is safe to drink. Official drinking-water safety requires certified laboratory testing.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Results](#results)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Technologies Used](#technologies-used)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Future Scope](#future-scope)
- [Author](#author)

---

## Problem Statement

Water quality depends on several measurable factors working together. Raw spreadsheets do not show how these measurements relate to potability, and missing values and uneven class counts make the data hard to model directly. This project cleans and prepares the data, trains classification models, and evaluates how accurately they predict the `Potability` label.

## Dataset

File: `water_quality_prediction_and_analysis.csv`

- **3,276 samples**, 9 features and 1 target (`Potability`)
- **Features:** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
- **Target:** `Potability` (0 = non-potable, 1 = potable)

| Check | Result |
|---|---|
| Missing values | `Sulfate` 781 (23.84%), `ph` 491 (14.99%), `Trihalomethanes` 162 (4.95%) |
| Duplicate rows | 0 |
| Class balance | 1,998 non-potable (60.99%) / 1,278 potable (39.01%) |

## Project Workflow

1. **Explore and clean:** check shape, missing values, duplicates and class counts.
2. **Visualize:** class balance, feature histograms, correlation heatmap, boxplots by potability.
3. **Prepare and train:**
   - Stratified 80/20 train-test split, done **before** any fitting.
   - Scikit-learn `Pipeline` + `ColumnTransformer` with **median imputation** fitted on training data only, so there is no data leakage.
   - `StandardScaler` for Logistic Regression only; tree-based models do not need scaling.
   - `class_weight="balanced"` in every model to handle the class imbalance.
4. **Evaluate and test:** accuracy, precision, recall, F1-score, confusion matrices, feature importance, a sample water reading, and saving the best model with `joblib`.

Models trained:

- Logistic Regression (`max_iter=1000`)
- Decision Tree (`max_depth=5`)
- Random Forest (`n_estimators=300`)

## Results

Metrics for the potable class (1) on the test set:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.5244 | 0.4146 | 0.5312 | 0.4658 |
| Decision Tree | 0.6280 | 0.5476 | 0.2695 | 0.3613 |
| **Random Forest** | **0.6494** | **0.5691** | **0.4180** | **0.4820** |

**Best model:** Random Forest (highest F1-score), saved as `best_water_quality_model.joblib`.

## Key Findings

- **Accuracy alone is misleading** because about 61% of samples are non-potable, so precision, recall and F1-score were also used.
- **Most important features:** `ph`, `Sulfate`, `Hardness` and `Chloramines` appear as the top four in both tree-based models. In the Random Forest the importance scores are very close, so no single feature clearly dominates.
- All features show a **weak correlation** with `Potability`, and the class distributions overlap heavily in the boxplots. This explains why overall performance is modest.

## Limitations

- Weak relationship between the measurements and the target limits how well any model can do.
- Missing values in `Sulfate` and `ph` were filled with a single median value, which is only a simple estimate.
- Accuracy of about 65% is not enough for real-world safety decisions.
- Predictions are not a substitute for certified laboratory testing against official standards.

## Technologies Used

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Repository Structure

```
.
├── Water_Quality_Prediction.ipynb              # Main project notebook
├── water_quality_prediction_and_analysis.csv   # Dataset
├── best_water_quality_model.joblib             # Saved best model (Random Forest)
└── README.md
```

## How to Run

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the dependencies**

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
   ```

3. **Open the notebook**

   ```bash
   jupyter notebook Water_Quality_Prediction.ipynb
   ```

   Run all cells from top to bottom. Keep the CSV file in the same folder as the notebook.

4. **Use the saved model**

   ```python
   import joblib
   import pandas as pd

   model = joblib.load("best_water_quality_model.joblib")

   sample = pd.DataFrame({
       "ph": [7.1], "Hardness": [195.0], "Solids": [21000.0],
       "Chloramines": [7.2], "Sulfate": [330.0], "Conductivity": [420.0],
       "Organic_carbon": [14.0], "Trihalomethanes": [66.0], "Turbidity": [3.9],
   })

   print("Predicted class:", model.predict(sample)[0])
   print("Probabilities [non-potable, potable]:", model.predict_proba(sample)[0])
   ```

## Future Scope

- Hyperparameter tuning (`GridSearchCV`) with cross-validation for more stable results.
- Stronger models such as Gradient Boosting, XGBoost or SVM, and techniques like SMOTE for imbalance.
- Smarter imputation (KNN or model-based) instead of a single median.
- Adjusting the decision threshold to favour precision and limit false "potable" predictions.
- Larger datasets with known source, time and location, validated against lab results.
- A simple Streamlit or Flask demo app with a clear "not lab proof" notice.

## Author

**[Your Name]**
[Your College Name]
VOIS AICTE Batch 2 (2026–2027)
GitHub: [@your-username](https://github.com/your-username)
