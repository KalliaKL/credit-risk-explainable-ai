# Credit Risk Prediction with Explainable AI

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-orange)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-green)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning project that predicts loan default risk using XGBoost and explains predictions using SHAP (SHapley Additive exPlanations) for regulatory compliance and transparency.

## Project Overview

I addressed a critical challenge in financial services: building high-performance credit risk models that are both accurate and explainable. Using the LendingClub loan dataset (2007-2018), I developed a gradient boosting model that achieves 0.920 AUC-ROC while maintaining full transparency through SHAP value explanations.

### Why This Matters

In regulated industries like banking, model explainability isn't optional—it's required. This project demonstrates how to:
- Build production-grade ML models for financial risk assessment
- Explain individual predictions to regulators, loan officers, and customers
- Identify and remove data leakage issues using explainable AI tools
- Handle severe class imbalance (80/20 paid/default split)

## Key Results

| Metric | Logistic Regression | XGBoost | Improvement |
|--------|---------------------|---------|-------------|
| **AUC-ROC** | 0.886 | **0.920** | +3.4 pts |
| **F1-Score** | 0.796 | **0.801** | +0.5 pts |

**Model Performance:**
- 0.920 AUC-ROC - Excellent discrimination between default and paid loans
- Full explainability using SHAP values for every prediction
- Regulatory compliant - Can explain why any loan was approved/rejected
- Production ready - No data leakage, uses only pre-approval features

## Sample Outputs

### SHAP Waterfall Plot - Individual Prediction Explanation
![SHAP Waterfall Plot](images/shap_waterfall.png)
*This plot shows exactly why the model predicted a specific loan would default. Each bar represents a feature's contribution to the prediction.*

### SHAP Summary Plot - Global Feature Importance
![SHAP Summary Plot](images/shap_beeswarm.png)
*Shows which features matter most across all predictions. Red = high feature value, Blue = low feature value.*

### ROC Curve Comparison
![ROC Curve](images/roc_comparison.png)
*XGBoost significantly outperforms logistic regression baseline.*

## Technical Implementation

### Tech Stack
- **Python 3.8+**
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Explainable AI:** SHAP
- **Visualization:** Matplotlib, Seaborn

### Key Features

**1. Robust Data Cleaning**
- Handled 1.3M+ loan records with 150+ original features
- Aggressive missing data handling (dropped columns >40% missing)
- Removed leaky variables identified through SHAP analysis

**2. Feature Engineering**
- Created `credit_history_length` from date fields
- One-hot encoded categorical variables
- Addressed class imbalance using `scale_pos_weight`

**3. Model Development**
- Baseline: Logistic Regression with balanced class weights
- Production: XGBoost with hyperparameter tuning
- Evaluation: AUC-ROC, F1-Score, confusion matrix analysis

**4. Explainable AI (The Differentiator)**
- SHAP TreeExplainer for gradient boosting models
- Global feature importance rankings
- Local explanations for individual predictions
- Waterfall plots showing feature contributions

## Repository Structure

```
credit-risk-explainable-ai/
├── README.md
├── requirements.txt
├── LICENSE
├── notebooks/
│   └── credit_risk_analysis.ipynb
├── images/
│   ├── shap_waterfall.png
│   ├── shap_beeswarm.png
│   └── roc_comparison.png
└── data/
    └── README.md (data download instructions)
```

## Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost==1.7.6 shap jupyter
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

### Data Download

1. Download the LendingClub dataset from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
2. Extract `accepted_2007_to_2018Q4.csv`
3. Place in the `data/` directory or update the path in the notebook

### Running the Analysis

1. Clone this repository:
```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-explainable-ai.git
cd credit-risk-explainable-ai
```

2. Launch Jupyter Notebook:
```bash
jupyter notebook notebooks/credit_risk_analysis.ipynb
```

3. Run cells sequentially from top to bottom
   - Expected runtime: 15-20 minutes on standard laptop
   - Large dataset (1M+ rows) requires ~8GB RAM

## Key Insights

### Top Predictive Features (from SHAP analysis):
1. **Interest Rate** - Higher rates correlate with higher default risk
2. **Loan Term** - 60-month loans default more than 36-month loans
3. **Debt-to-Income Ratio** - Classic credit risk indicator
4. **Credit Grade** - LendingClub's internal rating system
5. **Annual Income** - Higher income = lower default risk

### Data Leakage Discovery
During SHAP analysis, I identified that 'recoveries' was initially the top predictor. However, recovery amounts are only known *after* a loan defaults, making this a leaky variable. I removed it and retrained the model, demonstrating how explainable AI helps validate model integrity.

### Business Impact

**The Trade-off:**
- **False Positives (Type I):** Reject good loans → Lost revenue
- **False Negatives (Type II):** Approve bad loans → Direct losses 

This model optimizes for this trade-off using class weights, prioritizing the minimization of costly false negatives while maintaining reasonable approval rates.

##  Model Interpretation Example

**Scenario:** Loan officer reviews an application flagged as "high risk"

**Traditional Model Response:**
> "Our system predicts 78% probability of default."

**This Model's Response:**
> "Our system predicts 78% probability of default because:
> - Interest rate of 18.9% adds +0.21 to risk (high-risk tier)
> - DTI of 32% adds +0.15 to risk (above threshold)
> - 60-month term adds +0.12 to risk (longer exposure)
> - However, 10-year credit history reduces risk by -0.09
> 
> **Net effect:** High default probability"

This transparency enables:
- Regulatory audits
- Customer explanations
- Model debugging and improvement

## Future Enhancements

- [ ] Hyperparameter tuning using Optuna or GridSearchCV
- [ ] Cost-sensitive learning with actual dollar amounts
- [ ] Time-based validation (train on 2007-2015, test on 2016-2018)
- [ ] Model deployment as REST API using FastAPI
- [ ] A/B testing framework for model updates
- [ ] Integration with loan origination systems

## Lessons Learned

1. **Class Imbalance:** Using `scale_pos_weight` in XGBoost was more effective than SMOTE oversampling
2. **Feature Selection:** Removing high-cardinality categorical features prevented memory issues
3. **Explainability:** SHAP not only explains predictions but helps identify data quality issues
4. **Production Readiness:** Rigorous leaky variable removal is critical for real-world deployment
5. **Model Validation:** AUC-ROC >0.90 is excellent for consumer credit, but explainability is equally important

## References

- Dataset: [LendingClub Loan Data on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- SHAP Documentation: [https://shap.readthedocs.io/](https://shap.readthedocs.io/)
- XGBoost Guide: [https://xgboost.readthedocs.io/](https://xgboost.readthedocs.io/)

## About

**Project Author:** Kalliopi Kleisarchaki  
**Purpose:** Portfolio project demonstrating ML engineering and explainable AI skills  
**Contact:** (https://www.linkedin.com/in/kalliopi-kleisarchaki-397ba942/)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- LendingClub for providing the public dataset
- The SHAP team for their excellent explainability framework
- The XGBoost community for maintaining robust ML tools

---

**If you found this project helpful, please consider giving it a star!**

*Note: This is an educational project using publicly available data. Not intended for commercial loan decisions without additional validation and compliance review.*
