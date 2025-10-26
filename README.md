# Pulsar Classification Project — HTRU2 Dataset

## 🧩 Project Overview
This project focuses on detecting **pulsars**, highly magnetized rotating neutron stars, using machine learning models trained on the **HTRU2 dataset**.  
The dataset contains 17,897 observations of radio signal statistics, where each sample represents features extracted from the Integrated Pulse Profile (IP) and Dispersion Measure (DM).

---

## 🎯 Objectives
- Perform **exploratory data analysis (EDA)** on the dataset.  
- Train and evaluate baseline and ensemble models.  
- Optimize hyperparameters using `GridSearchCV`.  
- Interpret feature importance and build a reliable pulsar classifier.

---

## 📁 Dataset Description
| Feature | Description |
|----------|-------------|
| **Mean_IP** | Mean of integrated pulse profile |
| **Std_IP** | Standard deviation of integrated pulse profile |
| **Kurtosis_IP** | Kurtosis of integrated pulse profile |
| **Skewness_IP** | Skewness of integrated pulse profile |
| **Mean_DM** | Mean of DM-SNR curve |
| **Std_DM** | Standard deviation of DM-SNR curve |
| **Kurtosis_DM** | Kurtosis of DM-SNR curve |
| **Skewness_DM** | Skewness of DM-SNR curve |
| **Target** | Class label (1 = Pulsar, 0 = Non-Pulsar) |

The dataset was obtained from the **High Time Resolution Universe (HTRU)** survey.

---

## 🧠 Modeling Approach
1. **Data Preprocessing**
   - No missing values found.
   - Applied standard scaling (`StandardScaler`).
   - Handled class imbalance using class weighting.

2. **Models Used**
   - Logistic Regression (baseline)
   - Random Forest Classifier (ensemble model)

3. **Cross-Validation**
   - Used stratified 5-fold cross-validation with F1-score evaluation.

4. **Hyperparameter Tuning**
   - Optimized Random Forest parameters using GridSearchCV:
     ```python
     param_grid = {
         'n_estimators': [100, 200, 300],
         'max_depth': [None, 10, 20, 30],
         'min_samples_split': [2, 5, 10],
         'min_samples_leaf': [1, 2, 4],
         'bootstrap': [True, False]
     }
     ```

5. **Feature Importance**
   - `Kurtosis_IP`, `Mean_IP`, and `Skewness_IP` were identified as the most important features.

---

## 📊 Results Summary
| Metric | Logistic Regression | Random Forest (Tuned) |
|--------|---------------------|------------------------|
| Accuracy | 0.964 | **0.978** |
| Precision (Pulsars) | 0.75 | **0.90** |
| Recall (Pulsars) | **0.92** | 0.86 |
| F1-score (Pulsars) | 0.83 | **0.88–0.89** |

✅ **Conclusion:**  
The tuned Random Forest model outperformed Logistic Regression with strong generalization and high reliability.  
It effectively captures nonlinear signal patterns that distinguish pulsars from noise.

---

## 🪐 Future Improvements
- Apply **SMOTE** or **class-weighted boosting** to improve recall.
- Experiment with **XGBoost** or **LightGBM** for higher F1 performance.
- Extend pipeline for **real-time pulsar detection** in radio data streams.

---

## 🧰 Technologies Used
- Python 3.10+  
- NumPy, Pandas, Matplotlib, Seaborn  
- Scikit-learn  
- Imbalanced-learn (optional)  

---

## 🧩 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/htru2-pulsar-classifier.git
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open Jupyter Notebook and run step by step:
   ```bash
   jupyter notebook notebooks/HTRU2_Pulsar_Classification.ipynb
   ```

---

## 📦 Model Export
To save the trained model:
```python
import joblib
joblib.dump(rf, 'pulsar_random_forest.pkl')
```

To load it later:
```python
rf_loaded = joblib.load('pulsar_random_forest.pkl')
```

---

## 📚 References
- [HTRU2 Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/HTRU2)
- Keith, M. J. et al. (2010). *The High Time Resolution Universe Pulsar Survey*.  
  Monthly Notices of the Royal Astronomical Society, 409(2), 619–627.
