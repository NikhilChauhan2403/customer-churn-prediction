# Customer Churn Prediction & Retention Analytics

## 🚀 Live Demo

**Try the deployed application:** [Customer Churn Prediction](https://customer-churn-prediction-nikhil.streamlit.app/)

**GitHub Repository:** [View Source Code](https://github.com/NikhilChauhan2403/customer-churn-prediction)

---

An end-to-end Machine Learning project that predicts customer churn probability, segments customers by risk, and provides model-driven explanations to support customer retention decisions.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses customer information and service details to identify customers who are more likely to leave.

The application provides:
- Customer churn probability prediction.
- Low, Medium, and High risk segmentation.
- Individual prediction explanations using SHAP.
- Retention suggestions based on customer characteristics.
- Interactive Streamlit dashboard for exploring churn patterns.
## Dataset

**IBM Telco Customer Churn Dataset**

- Source: [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Total records: 7,043
- Total columns: 21
- Target variable: `Churn`
- Original churn rate: 26.54%

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Optuna
- SHAP
- Streamlit
- Joblib

## Machine Learning Workflow

1. Data cleaning and exploratory data analysis.
2. Feature engineering and preprocessing.
3. Stratified train-test split.
4. Training Logistic Regression, Random Forest, and XGBoost.
5. Hyperparameter optimization using Optuna.
6. Model evaluation using Precision, Recall, F1-score, Accuracy, and ROC-AUC.
7. Individual prediction explanations using SHAP.
8. Customer risk segmentation and retention suggestions.
9. Deployment through a Streamlit application.

## Model Performance

The tuned Random Forest was selected as the final model based on its F1-score and recall.

| Metric | Score |
|---|---:|
| Accuracy | 76.37% |
| Precision | 53.41% |
| Recall | 83.91% |
| F1-score | 65.28% |
| ROC-AUC | 86.53% |

*Metrics are measured on the project's test set.*

## Customer Risk Segmentation

| Risk Level | Churn Probability |
|---|---|
| Low Risk | Below 30% |
| Medium Risk | 30%–60% |
| High Risk | Above 60% |

These thresholds are initial operational choices, not business-validated optimal thresholds.

## Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) is used to understand which features influence the model's predictions.

The project includes:
- Global feature importance.
- Individual customer explanations.
- Positive SHAP values indicating movement towards churn.
- Negative SHAP values indicating movement away from churn.

## Retention Suggestions

The application generates suggestions based on customer characteristics, such as:
- Offering longer-contract incentives.
- Encouraging automatic payment methods.
- Reviewing pricing for customers with high monthly charges.
- Considering security and technical support packages.

These are heuristic suggestions, not proven retention interventions.

## Project Structure

```text
customer_churn_prediction/
├── data/
├── notebooks/
├── src/
├── models/
├── app/
│   └── app.py
├── reports/
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd customer_churn_prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app/app.py
```

## Future Improvements

- Validate risk thresholds using business costs.
- Add model monitoring and drift detection.
- Improve retention recommendation logic.
- Deploy the application publicly.

## Disclaimer

This project is developed for educational and analytical purposes. Predictions represent model-estimated probabilities, not guaranteed customer behaviour.
