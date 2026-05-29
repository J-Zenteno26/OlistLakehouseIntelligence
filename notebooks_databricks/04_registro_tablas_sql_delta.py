# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Registro de tablas Gold para SQL
# MAGIC
# MAGIC Este notebook toma las tablas Gold guardadas como Delta en Volumes
# MAGIC y las registra como tablas administradas en Unity Catalog.
# MAGIC
# MAGIC ## Objetivo
# MAGIC - Leer tablas Gold desde rutas Delta.
# MAGIC - Crear tablas administradas en `workspace.default`.
# MAGIC - Validar que puedan consultarse con SQL.
# MAGIC - Preparar la base para dashboards y análisis.

# COMMAND ----------

from pyspark.sql import functions as F
from datetime import datetime, timezone

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuración
# MAGIC
# MAGIC Las tablas Gold ya existen como Delta en el Volume.
# MAGIC Ahora las copiaremos como tablas administradas en Unity Catalog.

# COMMAND ----------

GOLD_BASE_PATH = "/Volumes/workspace/default/olist/gold/olist"

CATALOG_NAME = "workspace"
SCHEMA_NAME = "default"

print("GOLD_BASE_PATH:", GOLD_BASE_PATH)
print("CATALOG:", CATALOG_NAME)
print("SCHEMA:", SCHEMA_NAME)

# COMMAND ----------

# Validar que existan las carpetas Gold
display(dbutils.fs.ls(GOLD_BASE_PATH))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Definir tablas Gold a registrar

# COMMAND ----------

gold_tables = [
    "gold_order_summary",
    "gold_sales_by_month",
    "gold_sales_by_category",
    "gold_sales_by_state",
    "gold_seller_performance",
    "gold_delivery_performance",
    "gold_customer_satisfaction",
    "gold_ml_customer_satisfaction"
]

gold_tables

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Crear catálogo/esquema de trabajo
# MAGIC
# MAGIC En Free Edition normalmente ya existe `workspace.default`.
# MAGIC De todas formas, dejamos explícito el uso del catálogo y esquema.

# COMMAND ----------

spark.sql(f"USE CATALOG {CATALOG_NAME}")
spark.sql(f"USE SCHEMA {SCHEMA_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Registrar tablas administradas
# MAGIC
# MAGIC Leemos cada tabla Gold desde el Volume y la guardamos como tabla administrada.
# MAGIC
# MAGIC Importante:
# MAGIC - No usamos `LOCATION` apuntando al Volume.
# MAGIC - Creamos una tabla administrada con `saveAsTable`.
# MAGIC - Esto permite consultar por nombre desde SQL.

# COMMAND ----------

registered_tables = []

registration_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

for table_name in gold_tables:
    source_path = f"{GOLD_BASE_PATH}/{table_name}"
    full_table_name = f"{CATALOG_NAME}.{SCHEMA_NAME}.{table_name}"
    
    print(f"Registrando tabla: {full_table_name}")
    print(f"Origen: {source_path}")
    
    df = spark.read.format("delta").load(source_path)
    
    (
        df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(full_table_name)
    )
    
    registered_tables.append({
        "table_name": table_name,
        "full_table_name": full_table_name,
        "source_path": source_path,
        "rows": df.count(),
        "columns": len(df.columns),
        "registered_at_utc": registration_timestamp,
        "status": "OK"
    })

print("Registro de tablas finalizado.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Manifiesto de tablas registradas

# COMMAND ----------

registered_tables_df = spark.createDataFrame(registered_tables)

display(registered_tables_df)

# COMMAND ----------

# Guardar también el manifiesto como tabla administrada
manifest_table_name = f"{CATALOG_NAME}.{SCHEMA_NAME}.gold_registered_tables_manifest"

(
    registered_tables_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(manifest_table_name)
)

print("Manifiesto registrado como:", manifest_table_name)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Validar tablas disponibles en el catálogo

# COMMAND ----------

display(
    spark.sql(f"SHOW TABLES IN {CATALOG_NAME}.{SCHEMA_NAME}")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Validar consulta SQL sobre Gold

# COMMAND ----------

display(
    spark.sql("""
        SELECT
            order_purchase_year_month,
            total_orders,
            total_order_value,
            avg_order_value,
            avg_review_score
        FROM workspace.default.gold_sales_by_month
        ORDER BY order_purchase_year_month
    """)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Consulta SQL: Top categorías por ingresos

# COMMAND ----------

display(
    spark.sql("""
        SELECT
            product_category_name_english,
            total_revenue,
            total_orders,
            total_items_sold,
            avg_item_price
        FROM workspace.default.gold_sales_by_category
        ORDER BY total_revenue DESC
        LIMIT 10
    """)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Consulta SQL: Estados con más ventas

# COMMAND ----------

display(
    spark.sql("""
        SELECT
            customer_state,
            total_orders,
            total_customers,
            total_order_value,
            avg_order_value,
            avg_review_score
        FROM workspace.default.gold_sales_by_state
        ORDER BY total_order_value DESC
        LIMIT 10
    """)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Consulta SQL: Vendedores destacados

# COMMAND ----------

display(
    spark.sql("""
        SELECT
            seller_id,
            seller_city,
            seller_state,
            total_orders,
            total_revenue,
            late_rate,
            avg_review_score
        FROM workspace.default.gold_seller_performance
        ORDER BY total_revenue DESC
        LIMIT 10
    """)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Consulta SQL: Satisfacción del cliente

# COMMAND ----------

display(
    spark.sql("""
        SELECT
            review_group,
            total_orders,
            avg_order_value,
            avg_delivery_time_days,
            avg_delay_days,
            late_orders,
            avg_items_per_order,
            avg_freight_value
        FROM workspace.default.gold_customer_satisfaction
        ORDER BY total_orders DESC
    """)
)

# COMMAND ----------

# MAGIC %md
# MAGIC # Conclusiones
# MAGIC
# MAGIC Se registraron las tablas Gold como tablas administradas en Unity Catalog.
# MAGIC
# MAGIC ## Resultado
# MAGIC
# MAGIC Ahora las tablas pueden consultarse directamente con SQL:
# MAGIC
# MAGIC ```sql
# MAGIC SELECT *
# MAGIC FROM workspace.default.gold_order_summary;
# MAGIC ```
# MAGIC
# MAGIC ## Tablas registradas
# MAGIC
# MAGIC - `workspace.default.gold_order_summary`
# MAGIC - `workspace.default.gold_sales_by_month`
# MAGIC - `workspace.default.gold_sales_by_category`
# MAGIC - `workspace.default.gold_sales_by_state`
# MAGIC - `workspace.default.gold_seller_performance`
# MAGIC - `workspace.default.gold_delivery_performance`
# MAGIC - `workspace.default.gold_customer_satisfaction`
# MAGIC - `workspace.default.gold_ml_customer_satisfaction`
# MAGIC
# MAGIC ## Próximo paso
# MAGIC
# MAGIC Crear consultas SQL y visualizaciones para dashboard.