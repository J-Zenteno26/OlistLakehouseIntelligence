# Olist Lakehouse Intelligence

End-to-end Data Engineering and Machine Learning portfolio project using the Brazilian Olist e-commerce dataset.

## Project Objective

Build a Lakehouse-style data pipeline from raw CSV files to Bronze, Silver and Gold analytical layers, using pandas locally and Databricks with Delta Lake for the cloud-oriented version.

## Tech Stack

- Python
- pandas
- PySpark
- Databricks
- Delta Lake
- SQL
- scikit-learn
- Databricks AI/BI Dashboard

## Architecture

Raw CSV → Bronze → Silver → Gold → SQL KPIs → Dashboard → ML Baseline

## Data Source

Brazilian E-Commerce Public Dataset by Olist from Kaggle.

The dataset is not included in this repository. Download it from Kaggle and place the CSV files in:

`data/raw/olist/`

## Project Structure

Describe folders briefly.

## Pipeline

### Local Pipeline

- 00 Exploratory analysis
- 01 Bronze ingestion
- 02 Silver cleaning
- 03 Gold modeling
- 04 Databricks/AWS preparation

### Databricks Pipeline

- Bronze Delta ingestion
- Silver Delta transformations
- Gold Delta analytical model
- SQL KPI queries
- AI/BI Dashboard
- ML baseline

## Dashboard

Include screenshots.

## Machine Learning Baseline

Binary classification model to predict bad customer reviews using the Gold ML dataset.

Target:

- 1 = bad review
- 0 = good review

Baseline model:

- Logistic Regression
- threshold analysis
- class imbalance considered

## Key Results

- Built a complete Lakehouse pipeline.
- Created Gold analytical tables.
- Designed an executive Databricks dashboard.
- Prepared a ML dataset and trained a baseline classifier.
- Evaluated precision, recall, F1-score and threshold trade-offs.

## Next Improvements

- Add AWS S3 integration.
- Register Glue/Athena layer.
- Compare models: Random Forest, Gradient Boosting.
- Add MLflow experiment tracking.
- Create a pre-delivery prediction model.