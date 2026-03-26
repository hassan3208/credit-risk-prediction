# Credit Risk Prediction – Take Home Task

## Overview
This project implements an end-to-end pipeline for predicting customer default risk using transaction data.

The system includes:
- Data preprocessing and feature engineering
- A FastAPI service for serving predictions
- Considerations for production deployment and scaling

---

## Part 1: Data Engineering

### Approach
- Loaded transaction and label datasets using pandas
- Cleaned transaction descriptions (lowercase, removed punctuation and noise)
- Aggregated transaction-level data into customer-level features

### Core Features
- txn_count: total number of transactions
- total_debit: total outgoing money (negative values)
- total_credit: total incoming money
- avg_amount: average transaction amount

### Additional Features
- debit_credit_ratio: measures spending relative to income
- avg_txn_per_day: transaction frequency over time
- is_high_spender: flag for high average transaction value

### Text Features
Transaction descriptions were cleaned and combined into a single text field (`all_desc`).  
Keyword-based indicators were extracted:

- kw_rent
- kw_netflix
- kw_tesco
- kw_payroll
- kw_bonus

These features help capture behavioral patterns (e.g., stable income, recurring expenses).

### Final Dataset
The final dataset contains:
- One row per customer
- Engineered numerical and categorical features
- Target column: `defaulted_within_90d`

Saved at:

artifacts/training_set.csv


---

## Part 2: API Development

### Framework
FastAPI

### Endpoint
POST /predict

### Input
Customer-level features:
- txn_count
- total_debit
- total_credit
- avg_amount
- keyword indicators

### Output
- probability: likelihood of default
- prediction: binary classification (0 = no default, 1 = default)

---

## Key Challenges

- Designing meaningful features from a very small dataset
- Keeping text processing simple but still informative
- Ensuring feature consistency between training data and API input

---

## Tradeoffs

- Chose simple keyword-based text features instead of complex NLP
- Focused on clarity and speed instead of model optimization
- Retained `all_desc` column for interpretability, although it is not used in the model

---

## Monitoring

Track:
- API latency (<100ms target)
- Prediction distribution (detect anomalies)
- Data drift (feature distribution changes)
- Model performance over time

---

## Risks in Production

- Data drift: customer behavior may change over time
- Model overconfidence due to small training dataset
- Feature mismatch between training and live data
- Incomplete or noisy transaction descriptions

---

## AI Tools Usage

AI tools (ChatGPT) were used for:
- Structuring the pipeline
- Debugging implementation issues
- Generating boilerplate code

All logic and decisions were validated and adapted manually.

---

## How to Run

### Install dependencies

pip install -r requirements.txt


### Run data preparation

python data_prep/prepare_data.py


### Run API

uvicorn api.app:app --reload


### Test API
Open:

http://127.0.0.1:8000/docs

