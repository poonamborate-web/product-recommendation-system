<<<<<<< HEAD
# Hybrid Recommendation System

## Overview

This project is a production-ready hybrid recommendation system for fashion retail.

The system uses:

- ALS (Alternating Least Squares)
- BPR (Bayesian Personalized Ranking)
- Category Preference
- Price Preference
- Popularity Score

to generate personalized product recommendations.

---

## Features

- Personalized Top 3 Recommendations
- Hybrid Recommendation Engine
- Price Bucket Filtering
- Category Preference Matching
- Recency Weighted Interactions
- Model Saving using Pickle
- Batch Recommendation Generation
- Real-time Recommendation Support

---

## Project Structure

```text
recommendation_system/

├── data/
├── models/
├── output/
├── src/
├── requirements.txt
└── README.md
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Implicit Library
- ALS Model
- BPR Model

---

## How To Run

### Step 1

Install requirements

```bash
python -m pip install -r requirements.txt
```

### Step 2

Run training pipeline

```bash
python src/train.py
```

### Step 3

Run recommendation script

```bash
python src/recommend.py
```

---

## Input Data

The project uses:

- customer transaction data
- product data
- category data
- city tier mapping

---

## Output

The final output contains:

- customer_no
- recommended product_id
- product_name
- category
- tier
- recommendation score

---

## Recommendation Logic

The system combines:

- ALS collaborative filtering
- BPR ranking
- category similarity
- price affinity
- popularity score

to generate final recommendations.

---

## Production Use Cases

- Personalized Email Campaigns
- App Recommendations
- WhatsApp Marketing
- Customer Retention
- Cross Sell / Upsell
- Fashion Product Discovery

---

## Author

Poonam Borate
=======
# product-recommendation-system
>>>>>>> f4e93a84760dac766104555ec9ff0f5b5e96ba1f
