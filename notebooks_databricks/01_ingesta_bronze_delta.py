# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Ingesta Bronze Delta
# MAGIC
# MAGIC Este notebook ingesta archivos CSV del dataset Olist hacia una capa Bronze en formato Delta Lake.
# MAGIC
# MAGIC ## Objetivo
# MAGIC - Leer archivos CSV crudos.
# MAGIC - Mantener los datos cercanos al origen.
# MAGIC - Agregar metadata de ingesta.
# MAGIC - Guardar tablas Bronze en formato Delta.
# MAGIC - Generar un manifiesto de carga.
# MAGIC
# MAGIC ## Capa
# MAGIC Raw CSV → Bronze Delta

# COMMAND ----------

from pyspark.sql import functions as F
from datetime import datetime, timezone

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuración de rutas
# MAGIC
# MAGIC Estas rutas son placeholders. Deben ajustarse según el entorno:
# MAGIC
# MAGIC - En Databricks inicial: rutas internas del workspace/DBFS/Volumes.
# MAGIC - En AWS real: rutas S3.

# COMMAND ----------

PROJECT_NAME = "olist-lakehouse-intelligence"

# Ajustar cuando subamos los archivos a Databricks o S3
RAW_BASE_PATH = "/Volumes/workspace/default/olist/raw/olist"
BRONZE_BASE_PATH = "/Volumes/workspace/default/olist/bronze/olist"

print("RAW_BASE_PATH:", RAW_BASE_PATH)
print("BRONZE_BASE_PATH:", BRONZE_BASE_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Definir archivos fuente
# MAGIC
# MAGIC En Databricks no usaremos `Path.glob()` como en local.
# MAGIC Aquí declaramos explícitamente los archivos esperados del dataset.

# COMMAND ----------

csv_files = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv"
]

csv_files

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Timestamp de ingesta
# MAGIC
# MAGIC Este valor se agregará a cada registro para mantener trazabilidad.

# COMMAND ----------

ingestion_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

print("Timestamp de ingesta:", ingestion_timestamp)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Función de ingesta CSV → Bronze Delta
# MAGIC
# MAGIC Esta función cumple el mismo rol que nuestra ingesta local, pero usando Spark.
# MAGIC
# MAGIC Diferencia clave:
# MAGIC
# MAGIC - Local: `pd.read_csv()` y `df.to_parquet()`
# MAGIC - Databricks: `spark.read.csv()` y `df.write.format("delta")`

# COMMAND ----------

def ingest_csv_to_bronze_delta(file_name: str) -> dict:
    table_name = file_name.replace(".csv", "")
    
    input_path = f"{RAW_BASE_PATH}/{file_name}"
    output_path = f"{BRONZE_BASE_PATH}/{table_name}"
    
    df = (
        spark.read
        .option("header", "true") # usar header como encabezado
        .option("inferSchema", "false") # No inferir sobre los tipos de datos.
        .csv(input_path)
    )
    # es equivalente a pd.read_csv(file_path, dtype="string")
    
    raw_rows = df.count()
    raw_columns = len(df.columns)
    
    df_bronze = (
        df
        .withColumn("_source_file", F.lit(file_name))
        .withColumn("_bronze_table", F.lit(table_name))
        .withColumn("_ingested_at_utc", F.lit(ingestion_timestamp))
    )
    
    (
        df_bronze.write
        .format("delta")
        .mode("overwrite")
        .save(output_path)
    )
    
    return {
        "table_name": table_name,
        "source_file": file_name,
        "raw_rows": raw_rows,
        "raw_columns": raw_columns,
        "bronze_rows": df_bronze.count(),
        "bronze_columns": len(df_bronze.columns),
        "metadata_columns_added": 3,
        "output_path": output_path,
        "status": "OK"
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Ejecutar ingesta Bronze Delta

# COMMAND ----------

manifest = []

for file_name in csv_files:
    print(f"Ingestando: {file_name}")
    
    try:
        result = ingest_csv_to_bronze_delta(file_name)
        manifest.append(result)
        print(f"OK: {result['table_name']} → {result['bronze_rows']} filas")
        
    except Exception as e:
        error_result = {
            "table_name": file_name.replace(".csv", ""),
            "source_file": file_name,
            "raw_rows": None,
            "raw_columns": None,
            "bronze_rows": None,
            "bronze_columns": None,
            "metadata_columns_added": None,
            "output_path": None,
            "status": f"ERROR: {str(e)}"
        }
        manifest.append(error_result)
        print(f"ERROR en {file_name}: {e}")

print("Ingesta Bronze Delta finalizada.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Crear manifiesto Bronze

# COMMAND ----------

manifest_df = spark.createDataFrame(manifest)

display(manifest_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Guardar manifiesto Bronze en Delta
# MAGIC
# MAGIC Guardamos el manifiesto como una tabla más dentro de Bronze.

# COMMAND ----------

manifest_output_path = f"{BRONZE_BASE_PATH}/_bronze_manifest"

(
    manifest_df.write
    .format("delta")
    .mode("overwrite")
    .save(manifest_output_path)
)

print("Manifiesto guardado en:", manifest_output_path)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Validar lectura de una tabla Bronze Delta

# COMMAND ----------

orders_bronze_path = f"{BRONZE_BASE_PATH}/olist_orders_dataset"

orders_bronze = spark.read.format("delta").load(orders_bronze_path)

display(orders_bronze.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Revisar esquema
# MAGIC
# MAGIC En Bronze mantenemos todas las columnas originales como texto.
# MAGIC Las conversiones de fecha y número se realizarán en Silver.

# COMMAND ----------

orders_bronze.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Validar metadata agregada

# COMMAND ----------

display(
    orders_bronze.select(
        "_source_file",
        "_bronze_table",
        "_ingested_at_utc"
    ).limit(5)
)

# COMMAND ----------

# MAGIC %md
# MAGIC # Conclusiones
# MAGIC
# MAGIC Se creó una capa Bronze en formato Delta Lake usando PySpark.
# MAGIC
# MAGIC ## Decisiones aplicadas
# MAGIC
# MAGIC - Los CSV fueron leídos sin inferir esquema.
# MAGIC - Las columnas originales se mantienen como texto.
# MAGIC - Se agregaron columnas de metadata para trazabilidad.
# MAGIC - Cada tabla fue guardada en formato Delta.
# MAGIC - Se generó un manifiesto de ingesta.
# MAGIC
# MAGIC ## Próximo paso
# MAGIC
# MAGIC Crear la capa Silver Delta con PySpark, aplicando limpieza, tipado y reglas de calidad.