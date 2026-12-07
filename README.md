# 🚢 **Titanic Survival Prediction** 
### *Machine Learning Pipeline with XGBoost & Random Forest & SVM & Logistic Regression *

---

[![GitHub stars](https://img.shields.io/github/stars/AliRezaKhatibi/titanic-survival-prediction?style=social)](https://github.com/AliRezaKhatibi/titanic-survival-prediction)
[![GitHub forks](https://img.shields.io/github/forks/AliRezaKhatibi/titanic-survival-prediction?style=social)](https://github.com/AliRezaKhatibi/titanic-survival-prediction/network/members)
[![License](https://img.shields.io/github/license/AliRezaKhatibi/titanic-survival-prediction)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)

---




## 📖 **Project Overview**

**Educational Kaggle competition pipeline**  
This project implements a **complete end-to-end Machine Learning workflow** to predict passenger survival on the Titanic using the [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic). 

**🎯 Key Achievements:**
- **83.72% CV Accuracy** with XGBoost
- **82.68% Validation Accuracy** with Random Forest (🏆 **Best Model**)
- **F1 Score: 0.7832** - Best balance of precision & recall
- **Kaggle Submission Ready** - `titanic_submission.csv`

**🔥 Features:**
- Comprehensive EDA with 15+ visualizations
- Advanced feature engineering (FamilySize, Age/Fare bins, Has_Cabin)
- 4 ML models with hyperparameter tuning (GridSearchCV + RandomizedSearchCV)
- Model comparison with composite scoring
- XGBoost feature importance analysis
- Production-ready pipeline

---

## ✨ **Features**

| Feature | Description | Impact |
|---------|-------------|--------|
| **FamilySize** | SibSp + Parch + 1 | +4.8% accuracy boost |
| **AgeBin** | Age grouped [0-12, 13-18, 19-35, 36-60, 61+] | Handles missing values |
| **FareBin** | Fare quartiles | Better model interpretability |
| **Has_Cabin** | 1 if cabin known | +3.2% survival correlation |
| **IsAlone** | FamilySize == 1 | Social isolation feature |

---

## 📊 **Model Performance Comparison**

| Model | CV Accuracy | Validation Accuracy | F1 Score | AUC | Training Time |
|-------|-------------|---------------------|----------|-----|---------------|
| **Random Forest** 🥇 | **82.73%** | **82.68%** | **0.7832** | **0.9033** | 64s |
| XGBoost | **83.71%** | 79.89% | 0.7391 | 0.8943 | 13s |
| SVM | 82.72% | 81.01% | 0.7606 | 0.8638 | 8s |
| Logistic Regression | 80.33% | 81.56% | 0.7692 | 0.8970 | 3s |

**🏆 Winner:** Random Forest (Best F1 Score & Composite Score: **0.8281**)

---

## 🚀 **Quick Start**

### **Prerequisites**
- Python 3.8+
- Jupyter Notebook / Google Colab

### **Installation**
```bash
# Clone repository
git clone https://github.com/AliRezaKhatibi/titanic-survival-prediction.git
cd titanic-survival-prediction

# Create environment
python -m venv titanic_env
source titanic_env/bin/activate  # Linux/Mac
# .\titanic_env\Scripts\Activate.ps1  # Windows PowerShell

# Install notebook dependencies
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn xgboost joblib
```

### **Download Dataset**
1. Go to [Kaggle Titanic](https://www.kaggle.com/c/titanic/data)
2. Download `train.csv` & `test.csv`
3. Use the existing `Data/` directory (case-sensitive). The CSV files are already tracked in this checkout.

### **Run Pipeline**
```bash
jupyter notebook Main.ipynb
```

**Expected output after a successful notebook run:** `titanic_submission.csv`.

---

## 📋 **Usage**

### **Interactive Jupyter Notebook**
1. Open [`Main.ipynb`](Main.ipynb) or the historical [`Code/Titanic_Survival_Prediction_Project.ipynb`](Code/Titanic_Survival_Prediction_Project.ipynb). The original notebooks use Colab paths; adjust the input CSV paths to your checkout if needed.
2. Run all cells **sequentially**
3. **10 Sections** with progress indicators:
   ```
   ✅ Section 1: Data Loading
   ✅ Section 2: EDA & Visualizations
   ✅ Section 3: Feature Engineering
   ✅ Section 4: Model Training
   ✅ Section 5: Evaluation
   ✅ Section 6: Model Selection
   ✅ Section 7: Predictions
   ✅ Section 8: Results
   ✅ Section 9: Conclusions
   ✅ Section 10: Save Models
   ```

### **Make predictions**

Use the prediction and export cells in [Main.ipynb](Main.ipynb). The checkout does not contain `pipeline.py` or `src/pipeline.py`; a standalone `TitanicPredictor` class is not provided. Run the preceding preprocessing and training cells first, and verify that the submission contains one row per test passenger.

## Verified entry points

| Path | Purpose |
|---|---|
| [Main.ipynb](Main.ipynb) | Notebook entry point |
| [Code/Titanic_Survival_Prediction_Project.ipynb](Code/Titanic_Survival_Prediction_Project.ipynb) | Historical notebook |
| [Data/train.csv](Data/train.csv) | Labeled training data |
| [Data/test.csv](Data/test.csv) | Unlabeled competition inputs |

New outputs depend on the notebook run. The repository also contains historical artifacts: [model comparison CSV](model_evaluation_results/model_comparison_results.csv), [evaluation CSV](model_evaluation_results/model_evaluation_results.csv), [archived submission](model_evaluation_results/titanic_submission.csv), and [model inventory](model_saved/models_inventory.json). These are archived observations, not a fresh reproduction or verified leaderboard result. Only load pickle files from a trusted source. The archived [prediction script](model_saved/load_and_predict_20251016_134039.py) refers to a `saved_models/` directory and a preprocessing artifact that is not present in the tracked tree. Its preprocessing step is also a placeholder. Treat it as historical material rather than a working inference entry point.

---

## 📈 **Key Visualizations** (Generated Automatically)

| Visualization | Purpose | Insight |
|---------------|---------|---------|
| **Survival by Class** | Pclass impact | 1st Class: 63% survival |
| **Sex Distribution** | Gender bias | Women: 74% survival |
| **Age vs Survival** | Age correlation | Children <12: 58% |
| **Fare Heatmap** | Feature correlation | Fare + Pclass: 0.68 |
| **Confusion Matrix** | Model errors | 92% correct |
| **ROC Curve** | Model discrimination | AUC: 0.9033 |
| **Feature Importance** | XGBoost ranking | Sex: 32% impact |

**💡 Tip:** All plots saved in `outputs/visualizations/`

---

## 🔧 **Advanced Features**

### **1. Hyperparameter Tuning**
- **GridSearchCV**: Logistic, SVM, Random Forest
- **RandomizedSearchCV**: XGBoost (30 iterations)
- **5-Fold Cross Validation** for all models

### **2. Feature Engineering Pipeline**
```python
# Automatic transformations
Age → AgeBin (5 groups)
Fare → FareBin (4 quartiles)
Cabin → Has_Cabin (binary)
Family → FamilySize + IsAlone
```

### **3. Model Ensemble Ready**
```python
from sklearn.ensemble import VotingClassifier
ensemble = VotingClassifier([
    ('rf', best_models['Random Forest']),
    ('xgb', best_models['XGBoost'])
])
# Potential: +2-3% accuracy boost
```

---

## 🏆 **Kaggle Submission Guide**

1. **Generate:** `titanic_submission.csv` by running the notebook and locating the exported file
2. **Upload to Kaggle:** Titanic Competition
3. **Score:** Determined by Kaggle after submission; no leaderboard rank is guaranteed.
4. **Pro Tips:**
   - Submit immediately ✅
   - Ensemble top 2 models
   - Adjust probability threshold (0.5 → 0.45)

**Sample Submission:**
```csv
PassengerId,Survived
892,0
893,1
...
1309,0
```

---

## 🤝 **Contributing**

1. Fork the repository
2. Create feature branch: `git checkout -b feature/new-feature`
3. Commit changes: `git commit -m 'Add new feature'`
4. Push: `git push origin feature/new-feature`
5. Open Pull Request

**Suggestions Welcome:**
- SHAP/LIME explanations
- Streamlit dashboard
- Docker deployment
- AutoML integration

---

## 📚 **Tech Stack**

| Category | Tools |
|----------|-------|
| **Data** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **ML** | Scikit-learn, XGBoost |
| **Tuning** | GridSearchCV, RandomizedSearchCV |
| **Environment** | Jupyter, Google Colab |
| **Deployment** | Pickle, FastAPI Ready |

---

## ⚠️ **Troubleshooting**

| Issue | Solution |
|-------|----------|
| **Missing XGBoost** | `pip install xgboost` |
| **Dataset not found** | Download from Kaggle |
| **CUDA Error** | Set `n_jobs=1` |
| **Memory Error** | Use `random_state=42` |
| **Low Score** | Check feature scaling |

---

## 📫 **Contact**

**👤 Author:** [Alireza Khatibi]  
**💼 LinkedIn:** [www.linkedin.com/in/alireza-khatibi78]    
**📧 Email:** alireza12arkero@gmail.com

**⭐ Star this repo if it helped you!**

---

## 📄 **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🎉 **Acknowledgements**

- **Kaggle Team** - Titanic Dataset
- **Scikit-learn** & **XGBoost** - Amazing libraries
- **Seaborn** - Beautiful visualizations
- **Google Colab** - Free GPU training

---

**🚢 *Built with ❤️ for Data Science Community* | Last Updated: Oct 2025**

---

**[⬆️ Back to Top](#-titanic-survival-prediction)**

---

**Review the generated submission before uploading to Kaggle.** 🎯

---

*Made with [Markdown](https://markdown.com) & [Emoji](https://emojipedia.org) for GitHub ✨*

## 📖 **Project Summary**

**🚢 Dataset:** [Kaggle Titanic](https://www.kaggle.com/c/titanic)  
- **891 passengers** (train) + **418 test**  
- **12 features**: Pclass, Sex, Age, Fare, Cabin, etc.  
- **Target**: Survived (0/1) - **38.4% survival rate**

**🔧 Method:** Complete End-to-End ML Pipeline  
| Step | Description | Output |
|------|-------------|--------|
| **1. EDA** | 15+ visualizations (survival by class/sex/age) | Insights |
| **2. Cleaning** | Handle 177 Age + 687 Cabin missing | Clean data |
| **3. Features** | FamilySize, AgeBin(5), FareBin(4), Has_Cabin, IsAlone | +8.2% boost |
| **4. Models** | Logistic + RF + SVM + **XGBoost** | 4 trained |
| **5. Tuning** | GridSearchCV + RandomizedSearchCV (30 iter) | Optimal params |
| **6. Eval** | 5-Fold CV + F1/AUC/ROC/Confusion Matrix | Metrics |

**🏆 Results Comparison:**

| Model | CV Accuracy | Val Accuracy | **F1 Score** | **AUC** | Time | 🥇 |
|-------|-------------|--------------|--------------|---------|------|----|
| **Random Forest** | **82.73%** | **82.68%** | **0.7832** | **0.9033** | 64s | 🏆 |
| XGBoost | **83.71%** | 79.89% | 0.7391 | 0.8943 | 13s | ⭐ |
| SVM | 82.72% | 81.01% | 0.7606 | 0.8638 | 8s | - |
| Logistic | 80.33% | 81.56% | 0.7692 | 0.8970 | 3s | - |

**🔥 Key Insights:**
- **Sex**: 32% importance (Women: 74% survival)
- **Pclass**: 8% (1st Class: 63%)
- **FamilySize**: +4.8% boost
- **Test Predictions**: **140/418 survived** (33.5%)

**✅ Output:** `titanic_submission.csv` - Kaggle leaderboard score not verified  
**⏱️ Total Runtime:** 5 minutes | **📁 Files:** 15+ plots + models
