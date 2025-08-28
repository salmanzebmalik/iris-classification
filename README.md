# Iris Flower Classification

**Goal:** Classify Iris flowers into Setosa, Versicolor, or Virginica.  
**Dataset:** Built into scikit-learn (`load_iris`).  
**Tech stack:** Python, scikit-learn, pandas, matplotlib, Streamlit (optional app).

## 1. Problem
Multiclass classification (3 classes) using 4 numeric features: sepal length/width, petal length/width.

## 2. Data
Loaded from `sklearn.datasets.load_iris()` (no external download required).

## 3. Approach
- Baseline: Logistic Regression with StandardScaler
- Compare: SVC, Random Forest
- Validation: Stratified 5-fold cross-validation

## 4. Results
Report accuracy, macro-F1. Include confusion matrix.

## 5. Reproducibility
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook

streamlit run app/app.py
