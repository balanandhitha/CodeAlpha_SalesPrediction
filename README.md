# 📊 Sales Prediction using Python

A complete machine learning project for predicting future sales based on advertising spend across different channels (TV, Radio, and Newspaper).

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-orange)
![License](https://img.shields.io/badge/license-MIT-green)

## 🎯 Project Overview

This project implements a comprehensive sales prediction system that:
- **Predicts future sales** based on advertising expenditure across multiple channels
- **Analyzes the impact** of different advertising platforms on sales outcomes
- **Provides actionable insights** for optimizing marketing budget allocation
- **Compares multiple ML models** to find the best predictor

### Key Features
✅ Complete data pipeline (loading, cleaning, feature engineering)  
✅ 7 different regression models compared  
✅ Advanced feature engineering with interaction and polynomial terms  
✅ Comprehensive visualizations and business insights  
✅ ROI analysis for each advertising channel  
✅ Actionable recommendations for marketing strategy  

## 📁 Project Structure

```
CodeAlpha_SalesPrediction/
│
├── venv/                          # Virtual environment
├── src/                           # Source code modules
│   ├── __init__.py
│   ├── data_processing.py         # Data processing and feature engineering
│   └── modeling.py                # Model training and evaluation
│
├── models/                        # Saved models
│   └── sales_prediction_model.pkl
│
├── outputs/                       # Analysis outputs
│   ├── correlation_matrix.png
│   ├── feature_distributions.png
│   ├── scatter_relationships.png
│   ├── model_comparison.png
│   ├── predictions_vs_actual.png
│   ├── feature_importance.png
│   ├── model_results.csv
│   ├── feature_importance.csv
│   └── advertising_impact.csv
│
├── advertising.csv                # Dataset
├── requirements.txt               # Python dependencies
├── train.py                       # Main training script
├── analyze.py                     # Analysis and visualization script
├── test_run.py                    # Quick test script
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Clone or Download the Project
```bash
cd CodeAlpha_SalesPrediction
```

### 2. Create Virtual Environment
```powershell
# Windows
py -m venv venv
.\venv\Scripts\Activate.ps1

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
# Or use requirements.txt
pip install -r requirements.txt
```

### 4. Run Quick Test
```bash
python test_run.py
```

### 5. Train Models
```bash
python train.py
```

### 6. Generate Analysis & Visualizations
```bash
python analyze.py
```

## 📊 Dataset Information

**Source:** [Kaggle - Advertising.csv](https://www.kaggle.com/datasets/bumba5341/advertisingcsv)

**Description:** The dataset contains advertising spending data across different channels and corresponding sales figures.

### Features:
- **TV**: Advertising budget spent on TV (in thousands of dollars)
- **Radio**: Advertising budget spent on Radio (in thousands of dollars)
- **Newspaper**: Advertising budget spent on Newspaper (in thousands of dollars)
- **Sales**: Sales generated (in thousands of units) - *Target Variable*

### Dataset Statistics:
- **Total Records**: 200
- **Features**: 3 (after cleaning: 11 engineered features)
- **Target**: 1 (Sales)
- **Missing Values**: None
- **Outliers Removed**: 2 records

## 🔬 Methodology

### 1. Data Processing Pipeline
```python
✓ Data Loading & Validation
✓ Exploratory Data Analysis (EDA)
✓ Data Cleaning (duplicates, missing values, outliers)
✓ Feature Engineering:
  - Total Spend
  - Channel Ratios (TV_Ratio, Radio_Ratio, Newspaper_Ratio)
  - Interaction Features (TV×Radio, TV×Newspaper)
  - Polynomial Features (TV², Radio²)
✓ Train-Test Split (80-20)
✓ Feature Scaling (StandardScaler)
```

### 2. Models Implemented
1. **Linear Regression** ⭐ (Best Model)
2. Ridge Regression
3. Lasso Regression
4. ElasticNet
5. Decision Tree Regressor
6. Random Forest Regressor
7. Gradient Boosting Regressor

### 3. Evaluation Metrics
- **R² Score**: Coefficient of determination
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **Cross-Validation**: 5-fold CV for model validation

## 📈 Results

### Best Model Performance
**Model:** Linear Regression

| Metric | Value |
|--------|-------|
| R² Score | **0.9940** (99.40% variance explained) |
| RMSE | $0.403K |
| MAE | $0.320K |
| MAPE | 3.02% |
| CV Mean R² | 0.9865 |

### Advertising Impact Analysis

| Channel | ROI per $1K Spent | Efficiency | Recommendation |
|---------|-------------------|------------|----------------|
| 📻 **Radio** | **+$1.796K** | ⭐⭐⭐ High | **INVEST MORE** (15-20% increase) |
| 📺 **TV** | **+$0.483K** | ⭐⭐ High | Maintain/Optimize |
| 📰 **Newspaper** | **-$0.134K** | ⚠️ Low | **REDUCE** or Reallocate |

### Key Insights

1. **📻 Radio Advertising is the Most Effective**
   - Highest ROI: $1.80 return per $1 spent
   - Currently only 11.6% of budget
   - **Recommendation**: Increase to ~84% of budget

2. **📺 TV Advertising Shows Positive Returns**
   - Moderate ROI: $0.48 return per $1 spent
   - Currently 73.5% of budget
   - **Recommendation**: Reduce to ~22% and reallocate

3. **📰 Newspaper Advertising is Ineffective**
   - Negative ROI: -$0.13 per $1 spent
   - **Recommendation**: Discontinue or significantly improve targeting

4. **💡 Optimal Budget Allocation**
   - Radio: 84% (from current 12%)
   - TV: 22% (from current 73%)
   - Newspaper: Minimal or zero

## 📊 Visualizations

The `analyze.py` script generates comprehensive visualizations:

1. **Correlation Matrix** - Shows relationships between all features
2. **Feature Distributions** - Histograms with KDE for each variable
3. **Scatter Relationships** - TV/Radio/Newspaper vs Sales with trend lines
4. **Model Comparison** - Performance comparison across all models
5. **Predictions vs Actual** - Prediction accuracy visualization
6. **Feature Importance** - Top contributing features

All visualizations are saved in the `outputs/` folder.

## 🔧 Usage Examples

### Training a New Model
```python
from src.data_processing import process_data_pipeline
from src.modeling import SalesPredictionModel

# Process data
X_train, X_test, y_train, y_test, processor = process_data_pipeline(
    filepath="advertising.csv",
    use_scaling=True,
    engineer_features_flag=True
)

# Train model
model_trainer = SalesPredictionModel()
model_trainer.initialize_models()
results = model_trainer.train_all_models(X_train, y_train, X_test, y_test)

# Save model
model_trainer.save_model("models/my_model.pkl")
```

### Making Predictions
```python
from src.modeling import SalesPredictionModel

# Load saved model
model = SalesPredictionModel()
model.load_model("models/sales_prediction_model.pkl")

# Prepare new data
import pandas as pd
new_data = pd.DataFrame({
    'TV': [200.0],
    'Radio': [30.0],
    'Newspaper': [40.0]
})

# Make prediction
prediction = model.predict(new_data)
print(f"Predicted Sales: ${prediction[0]:.2f}K")
```

## 📚 Dependencies

```
pandas>=2.1.4
numpy>=1.26.2
scikit-learn>=1.3.2
matplotlib>=3.8.2
seaborn>=0.13.0
joblib>=1.3.2
```

## 🎓 What I Learned

- End-to-end machine learning pipeline development
- Feature engineering techniques (interaction, polynomial)
- Model comparison and selection strategies
- Business insight generation from ML models
- ROI analysis for marketing budget optimization
- Data visualization best practices
- Python project structuring and modularization

## 🚀 Future Enhancements

- [ ] Add time series forecasting capabilities
- [ ] Implement hyperparameter tuning (GridSearchCV)
- [ ] Add interactive dashboard (Streamlit/Dash)
- [ ] Include more advanced models (XGBoost, LightGBM)
- [ ] API endpoint for real-time predictions
- [ ] A/B testing simulation module
- [ ] Customer segmentation analysis

## 📝 Project Highlights

✅ **Professional Code Structure** - Modular, reusable, well-documented  
✅ **Complete Pipeline** - From raw data to actionable insights  
✅ **Multiple Models** - Comprehensive comparison of 7 algorithms  
✅ **Business Focus** - ROI analysis and strategic recommendations  
✅ **Visualizations** - 6 publication-quality plots  
✅ **High Accuracy** - 99.4% variance explained (R² = 0.994)  

## 👨‍💻 Author

**CodeAlpha Internship Project**

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Dataset: [Kaggle - Advertising.csv](https://www.kaggle.com/datasets/bumba5341/advertisingcsv)
- scikit-learn documentation
- Python data science community

---

⭐ **If you found this project helpful, please consider giving it a star!**

## 📞 Contact

For questions or feedback, please open an issue in the repository.

---

**Built with ❤️ using Python and Machine Learning**
