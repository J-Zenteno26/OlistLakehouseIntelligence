# Olist Lakehouse Intelligence

End-to-end Data Engineering and Machine Learning portfolio project using the Brazilian Olist e-commerce dataset.

This project builds a Lakehouse-style data pipeline from raw CSV files to Bronze, Silver and Gold analytical layers, using both a local pandas/Parquet workflow and a Databricks Delta Lake workflow. It also includes SQL KPI analysis, a Databricks AI/BI dashboard and a Machine Learning baseline model for customer satisfaction prediction.

---

## Project Objective

The objective of this project is to design and implement a modern Data Engineering pipeline that transforms raw e-commerce data into clean, reliable and business-ready analytical datasets.

The project covers:

* Raw data exploration
* Bronze ingestion
* Silver cleaning and transformation
* Gold analytical modeling
* Databricks Delta Lake implementation
* SQL KPI analysis
* AI/BI dashboard creation
* Machine Learning baseline model

---

## Tech Stack

* Python
* pandas
* NumPy
* PySpark
* Databricks
* Delta Lake
* SQL
* scikit-learn
* Databricks AI/BI Dashboard
* Git / GitHub

---

## Architecture

```text
Raw CSV
   ↓
Bronze Layer
   ↓
Silver Layer
   ↓
Gold Layer
   ↓
SQL KPIs
   ↓
Databricks AI/BI Dashboard
   ↓
Machine Learning Baseline
```

### Local Architecture

```text
CSV files → pandas → Parquet → Gold analytical tables
```

### Databricks Architecture

```text
CSV files in Databricks Volumes
        ↓
PySpark ingestion
        ↓
Bronze Delta tables
        ↓
Silver Delta tables
        ↓
Gold Delta tables
        ↓
Unity Catalog registered tables
        ↓
SQL datasets
        ↓
AI/BI Dashboard
        ↓
ML Baseline
```

---

## Data Source

Brazilian E-Commerce Public Dataset by Olist from Kaggle.

The dataset is not included in this repository.
Download it from Kaggle and place the CSV files in:

```text
data/raw/olist/
```

Expected source files:

```text
olist_customers_dataset.csv
olist_geolocation_dataset.csv
olist_order_items_dataset.csv
olist_order_payments_dataset.csv
olist_order_reviews_dataset.csv
olist_orders_dataset.csv
olist_products_dataset.csv
olist_sellers_dataset.csv
product_category_name_translation.csv
```

---

## Project Structure

```text
OlistLakehouseIntelligence/
│
├── dashboard/
│   └── screenshots/              # Dashboard screenshots used in the README
│
├── docs/                         # Technical documentation and project notes
│
├── notebooks/                    # Local development notebooks using pandas and Parquet
│   ├── 00_exploracion_dataset.ipynb
│   ├── 01_ingesta_bronze.ipynb
│   ├── 02_limpieza_silver.ipynb
│   ├── 03_modelo_gold.ipynb
│   └── 04_preparacion_databricks_y_aws.ipynb
│
├── notebooks_databricks/         # Databricks notebooks using PySpark, Delta Lake and SQL
│   ├── 01_ingesta_bronze_delta.py
│   ├── 02_limpieza_silver_delta.py
│   ├── 03_modelo_gold_delta.py
│   ├── 04_registro_tablas_sql_delta.py
│   ├── 05_consultas_sql_kpis.py
│   └── 06_ml_baseline_customer_satisfaction.py
│
├── sql/                          # SQL queries used for analysis and dashboard datasets
│
├── src/                          # Optional reusable source code modules
│
├── .gitignore                    # Excludes local data, Delta logs, environments and temporary files
├── README.md                     # Main project documentation
└── requirements.txt              # Python dependencies for local execution
```

The `data/` directory is excluded from version control because it contains raw, Bronze, Silver and Gold data files generated locally during the pipeline execution.

---

## Pipeline

### Local Pipeline

The local pipeline was developed first to prototype and validate the data flow using pandas and Parquet.

| Notebook                                | Description                                              |
| --------------------------------------- | -------------------------------------------------------- |
| `00_exploracion_dataset.ipynb`          | Initial dataset exploration and profiling                |
| `01_ingesta_bronze.ipynb`               | Raw CSV ingestion into Bronze Parquet                    |
| `02_limpieza_silver.ipynb`              | Data cleaning, typing and normalization                  |
| `03_modelo_gold.ipynb`                  | Gold analytical tables for business and ML               |
| `04_preparacion_databricks_y_aws.ipynb` | Preparation for Databricks and AWS-oriented architecture |

### Databricks Pipeline

The Databricks pipeline migrates the local workflow into a Lakehouse-oriented implementation using PySpark and Delta Lake.

| Notebook                                  | Description                                                 |
| ----------------------------------------- | ----------------------------------------------------------- |
| `01_ingesta_bronze_delta.py`              | Ingests raw CSV files into Bronze Delta tables              |
| `02_limpieza_silver_delta.py`             | Cleans and transforms Bronze Delta tables into Silver Delta |
| `03_modelo_gold_delta.py`                 | Builds Gold analytical Delta tables                         |
| `04_registro_tablas_sql_delta.py`         | Registers Gold tables in Unity Catalog for SQL queries      |
| `05_consultas_sql_kpis.py`                | Creates SQL queries for KPIs and dashboard datasets         |
| `06_ml_baseline_customer_satisfaction.py` | Trains a Machine Learning baseline model                    |

---

## Data Layers

### Bronze Layer

The Bronze layer stores the first structured version of the raw data.

Main decisions:

* Preserve the original data as much as possible.
* Read all columns as strings.
* Add ingestion metadata.
* Avoid business transformations at this stage.

### Silver Layer

The Silver layer contains cleaned, typed and normalized data.

Main transformations:

* Date conversion
* Numeric conversion
* Text normalization
* Category translation
* Geolocation deduplication
* Delivery time calculations
* Review-related feature creation

### Gold Layer

The Gold layer contains business-ready analytical tables.

Generated Gold tables:

* `gold_order_summary`
* `gold_sales_by_month`
* `gold_sales_by_category`
* `gold_sales_by_state`
* `gold_seller_performance`
* `gold_delivery_performance`
* `gold_customer_satisfaction`
* `gold_ml_customer_satisfaction`

---

## Dashboard

The project includes a Databricks AI/BI dashboard built from Gold Delta tables.

The dashboard summarizes business performance, sales behavior, logistics risk, customer satisfaction patterns and the Machine Learning dataset preparation.

### Executive Overview

This page provides a high-level summary of the business, including total orders, customers, revenue, average order value, review score, late delivery rate and bad review rate. It also shows monthly revenue evolution, revenue by customer state and top product categories by revenue.

<img width="1482" height="656" alt="Executive Overview dashboard" src="https://github.com/user-attachments/assets/0affcc02-348d-42f3-960a-a6a7530903ae" />

### Sales Analysis

This page explores commercial performance across time, product categories, customer states and payment methods. It highlights revenue trends, top-performing categories, geographic revenue concentration and order behavior by payment type.

<img width="1479" height="642" alt="Sales Analysis dashboard" src="https://github.com/user-attachments/assets/ddbac27b-44ca-453c-877f-0bf10e701ed2" />

### Logistics & Sellers

This page analyzes delivery performance, seller behavior and logistics risk. It compares delivery status, average review score by delivery group, average delivery delay and top sellers by revenue.

<img width="1523" height="600" alt="Logistics and Sellers dashboard" src="https://github.com/user-attachments/assets/d34741b1-9bee-4ef2-b676-95b1ed0c2392" />

### Customer Satisfaction & Machine Learning

This page connects customer satisfaction analysis with the Machine Learning objective. It shows review group distribution, delivery delay by review group, delivery time by satisfaction group and bad review rate by delivery group.

<img width="1373" height="646" alt="Customer Satisfaction and Machine Learning dashboard" src="https://github.com/user-attachments/assets/145fcf1e-570e-4249-ae97-28c609ee07bc" />

---

## Machine Learning Baseline

A binary classification model was trained to predict bad customer reviews using the Gold ML dataset.

### Target Variable

```text
target_bad_review
```

| Value | Meaning     |
| ----: | ----------- |
|     1 | Bad review  |
|     0 | Good review |

Neutral reviews were excluded from the baseline model to create a clearer binary classification problem.

### Baseline Model

* Logistic Regression
* Class imbalance considered
* Threshold analysis performed
* Metrics focused on the minority class: `bad_review`

### Machine Learning Results

Because the target variable is imbalanced, the model was evaluated using precision, recall, F1-score and threshold analysis instead of relying only on accuracy.

| Class       | Precision | Recall | F1-score | Support |
| ----------- | --------: | -----: | -------: | ------: |
| good_review |      0.92 |   0.88 |     0.90 |  15,195 |
| bad_review  |      0.47 |   0.57 |     0.52 |   2,888 |

Overall results:

| Metric            | Value |
| ----------------- | ----: |
| Accuracy          |  0.83 |
| Macro F1-score    |  0.71 |
| Weighted F1-score |  0.84 |

A threshold analysis was also performed to evaluate the trade-off between precision and recall for the `bad_review` class. The best F1-score for bad reviews was achieved around a threshold of `0.60`.

### Data Leakage Consideration

This baseline includes logistics variables such as:

* `delivery_delay_days`
* `customer_delivery_time_days`
* `is_late`

These variables are available only after the delivery process. Therefore, this model is useful for post-delivery satisfaction risk analysis.

A future pre-delivery model should exclude these variables and use only information available at purchase time.

---

## Key Results

* Built an end-to-end Lakehouse-style pipeline from raw CSV files to Bronze, Silver and Gold analytical layers.
* Implemented both a local pandas/Parquet version and a Databricks Delta Lake version.
* Created Gold analytical tables for business KPIs, logistics analysis, seller performance and customer satisfaction.
* Designed an executive Databricks AI/BI dashboard using SQL datasets from Gold Delta tables.
* Prepared a Machine Learning dataset to predict bad customer reviews.
* Trained a Logistic Regression baseline classifier.
* Evaluated model performance using precision, recall, F1-score, class imbalance analysis and threshold tuning.

---

## Current Scope

This project includes a full local and Databricks-based Lakehouse pipeline.

The AWS architecture was prepared and documented as part of the cloud-oriented design, but the current implementation focuses on Databricks Free Edition, Delta Lake, SQL analytics, dashboarding and Machine Learning baseline modeling.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/J-Zenteno26/OlistLakehouseIntelligence.git
cd OlistLakehouseIntelligence
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the Brazilian Olist e-commerce dataset from Kaggle and place the CSV files in:

```text
data/raw/olist/
```

### 5. Run the local notebooks

Run the local notebooks in order:

```text
00_exploracion_dataset.ipynb
01_ingesta_bronze.ipynb
02_limpieza_silver.ipynb
03_modelo_gold.ipynb
04_preparacion_databricks_y_aws.ipynb
```

### 6. Run the Databricks notebooks

Import the notebooks from:

```text
notebooks_databricks/
```

Execute them in order:

```text
01_ingesta_bronze_delta.py
02_limpieza_silver_delta.py
03_modelo_gold_delta.py
04_registro_tablas_sql_delta.py
05_consultas_sql_kpis.py
06_ml_baseline_customer_satisfaction.py
```

---

## Next Improvements

* Add AWS S3 integration for the Lakehouse storage layer.
* Register external tables using AWS Glue Data Catalog.
* Query Gold tables from Amazon Athena.
* Add MLflow experiment tracking.
* Compare Logistic Regression against Random Forest or Gradient Boosting.
* Build a stricter pre-delivery prediction model excluding post-delivery variables.
* Improve feature engineering for customer satisfaction prediction.

---

## Author

Jeanette Zenteno
Data Engineering & Machine Learning portfolio project.
