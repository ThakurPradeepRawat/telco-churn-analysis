# Telco Customer Churn & Revenue Risk Analysis

An end-to-end data analytics project using Python, pandas, SQL, visualization, and machine learning to understand customer churn in a telecommunications company.

The project explores customer demographics, subscribed services, contract types, payment methods, tenure, and billing information to identify customer groups associated with higher churn. It also estimates the monthly charges associated with churned customers and builds a baseline model to estimate churn probability.

---

## Project objectives

- Understand the overall customer churn and retention situation.
- Clean and validate the Telco Customer Churn dataset.
- Explore churn patterns across customer, service, contract, and payment segments.
- Analyze the relationship between tenure, monthly charges, and churn.
- Quantify monthly charges associated with customers who churned.
- Perform SQL-based analysis using SQLite.
- Build and evaluate a baseline churn classification model.
- Translate analytical findings into practical retention recommendations.

## Dataset

**File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains **7,043 customer records and 21 original columns**. Each row represents one customer.

### Main fields

| Category | Example columns |
|---|---|
| Customer profile | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Tenure | `tenure` |
| Phone and internet | `PhoneService`, `MultipleLines`, `InternetService` |
| Additional services | `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Contract and billing | `Contract`, `PaperlessBilling`, `PaymentMethod` |
| Charges | `MonthlyCharges`, `TotalCharges` |
| Target | `Churn` |

The target column is `Churn`, with values `Yes` and `No`.

> **Data note:** `TotalCharges` is stored as text in the source file. Blank values are converted to missing numeric values during cleaning. The notebook inspects these records and uses a modelling pipeline to impute missing numeric values for model training.

## Key findings

The following figures are calculated from the supplied Telco Customer Churn dataset:

| Metric | Result |
|---|---:|
| Total customers | 7,043 |
| Churned customers | 1,869 |
| Retained customers | 5,174 |
| Overall churn rate | 26.54% |
| Retention rate | 73.46% |
| Average monthly charges | Approximately $64.76 |
| Average tenure | Approximately 32.37 months |
| Monthly charges associated with churned customers | Approximately $139,130.85 |

### Notable churn patterns

- Month-to-month contract customers have a higher observed churn rate than customers on one-year or two-year contracts.
- Churn is comparatively high among customers in their first year.
- Fiber optic customers show a higher observed churn rate than DSL customers in this dataset.
- Electronic-check customers have a higher observed churn rate than customers using automatic payment methods.
- Customers without certain add-on services, including Online Security and Tech Support, show higher observed churn rates.

These are descriptive associations. They do not establish that a contract, service, or payment method directly causes or prevents churn.

## Analysis workflow

The Jupyter notebook follows this workflow:

1. **Import libraries and load data** — load the CSV and inspect its dimensions and columns.
2. **Data quality assessment** — review data types, missing values, duplicate rows, and duplicate customer IDs.
3. **Data cleaning** — trim text values, convert charge and numeric fields, and create a binary churn target.
4. **Business KPIs** — calculate customer count, churn, retention, average charges, tenure, and monthly charges associated with churned customers.
5. **Exploratory data analysis** — examine numerical distributions and churn distribution.
6. **Customer segmentation** — compare churn across contracts, internet services, payment methods, demographics, and subscribed services.
7. **Tenure analysis** — compare churn across tenure groups.
8. **Financial analysis** — compare monthly charges, tenure, and total charges by churn status.
9. **Correlation analysis** — inspect correlations among selected numeric fields.
10. **Revenue exposure scenarios** — calculate illustrative retention scenarios.
11. **SQL analysis** — run SQL queries against an in-memory SQLite table.
12. **Machine learning** — train and evaluate a logistic regression baseline.
13. **Business recommendations** — summarize potential retention actions and project limitations.

## Visualizations

The notebook generates visualizations including:

- Customer churn distribution.
- Histograms of tenure and customer charges.
- Churn rate by contract type.
- Churn rate by internet service and payment method.
- Churn rate by tenure group.
- Monthly charges and tenure comparisons by churn status.
- Correlation matrix.
- Confusion matrix and ROC curve for the classification model.

## SQL analysis

The notebook loads the cleaned analysis table into an in-memory SQLite database and demonstrates queries for:

- Overall churn rate.
- Churn by contract.
- Churn by payment method.
- Monthly charges and average charges by churn status.

The SQL section is intended to demonstrate analytical SQL workflow. The main notebook analysis is performed with Python and pandas.

## Machine learning

A **Logistic Regression** classifier is used as a baseline model.

### Modelling approach

- Target: `ChurnFlag` (`1` = churned, `0` = retained).
- Excludes `customerID` because it is an identifier.
- Excludes the original target and derived target from the predictors to avoid target leakage.
- Uses a stratified train/test split.
- Imputes missing numeric values with the median.
- Imputes missing categorical values with the most frequent category.
- Scales numeric features.
- One-hot encodes categorical features.
- Uses `class_weight="balanced"` to account for the difference in churn and non-churn class sizes.

### Evaluation metrics

The notebook reports:

- ROC-AUC
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC curve

Model scores are generated when the notebook is run. They are not hard-coded in this README.

> **Model limitation:** This is a baseline educational model using a random train/test split. Its scores should not be treated as evidence of production readiness. Before deployment, use temporal validation where possible, assess probability calibration, review decision thresholds and business costs, monitor model drift, and perform privacy and fairness reviews.

## Business recommendations

Based on the observed patterns, potential areas for further investigation include:

1. **Early-tenure retention:** Improve onboarding and check customer satisfaction during the first year.
2. **Contract experience:** Understand why month-to-month customers leave and test suitable longer-term plan incentives.
3. **Fiber optic experience:** Investigate network quality, installation, pricing, and customer support feedback.
4. **Payment experience:** Review the payment journey for electronic-check customers and test whether easier automatic payment setup helps.
5. **Service adoption:** Evaluate whether relevant security and technical support offers improve customer outcomes.

Retention campaigns should be tested rather than assumed to work. A controlled experiment comparing an intervention group with a control group can help measure whether an action actually reduces churn.

## Repository structure

A simple repository layout:

```text
telco-customer-churn-analysis/
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── Telco_Customer_Churn_Complete_Analysis.ipynb
├── README.md
└── requirements.txt
```

Keep the dataset in the same directory as the notebook for the simplest setup. Do not commit sensitive or restricted customer data to a public repository. Check the dataset's usage terms before redistribution.

## Installation and setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd telco-customer-churn-analysis
```

Replace `<your-repository-url>` with your actual GitHub repository URL.

### 2. Create and activate a virtual environment (recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Create a `requirements.txt` file containing:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
ipython
```

Then install:

```bash
pip install -r requirements.txt
```

SQLite is included with Python, so a separate database server is not required for the notebook's SQL examples.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Telco_Customer_Churn_Complete_Analysis.ipynb`.

### 5. Run the notebook

Run the notebook cells from top to bottom. If the CSV is not found in the notebook's current directory, the notebook attempts to provide a Google Colab upload option; otherwise, it asks for the CSV path.

You can also use Google Colab by uploading the notebook and the CSV file.

## Tools and technologies

- **Language:** Python
- **Data manipulation:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **SQL:** SQLite
- **Machine learning:** scikit-learn
- **Environment:** Jupyter Notebook / Google Colab
- **Version control:** Git and GitHub

## Limitations and responsible interpretation

- The dataset is a customer snapshot and does not provide a complete time series of customer events.
- Segment comparisons show association, not causation.
- The sum of monthly charges for churned customers is a descriptive estimate of charges associated with those customers; it is not audited revenue loss or a forecast.
- Illustrative retention scenarios are assumptions, not predictions of actual recovered revenue.
- The baseline model may perform differently on future customers.
- The dataset does not include all potentially useful information, such as complaint history, network performance, competitor offers, or customer interactions.
- Do not use model scores as the sole basis for customer treatment.

## Author

**Pradeep Rawat**  
Data Analyst

- LinkedIn: [linkedin.com/in/thakur-pradeep-rawat](https://linkedin.com/in/thakur-pradeep-rawat/)
- GitHub: [github.com/ThakurPradeepRawat](https://github.com/ThakurPradeepRawat)

---

If you find this project useful, consider giving the repository a star on GitHub.
