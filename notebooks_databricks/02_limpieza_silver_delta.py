# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Limpieza Silver Delta
# MAGIC
# MAGIC Este notebook construye la capa Silver en Databricks usando PySpark y Delta Lake.
# MAGIC
# MAGIC ## Objetivo
# MAGIC - Leer tablas Bronze Delta.
# MAGIC - Limpiar textos.
# MAGIC - Convertir fechas y columnas numéricas.
# MAGIC - Normalizar ciudades, estados, categorías y métodos de pago.
# MAGIC - Crear variables derivadas.
# MAGIC - Guardar tablas Silver en formato Delta.
# MAGIC
# MAGIC ## Flujo
# MAGIC Bronze Delta → Silver Delta

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StringType, IntegerType, DoubleType, BooleanType
from datetime import datetime, timezone

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuración de rutas
# MAGIC
# MAGIC Usamos Volumes para almacenar datos y Workspace para notebooks.
# MAGIC La capa Bronze ya existe. Ahora escribiremos la capa Silver.

# COMMAND ----------

BRONZE_BASE_PATH = "/Volumes/workspace/default/olist/bronze/olist"
SILVER_BASE_PATH = "/Volumes/workspace/default/olist/silver/olist"

print("BRONZE_BASE_PATH:", BRONZE_BASE_PATH)
print("SILVER_BASE_PATH:", SILVER_BASE_PATH)

# COMMAND ----------

# Validación rápida: revisar que existan las tablas Bronze
display(dbutils.fs.ls(BRONZE_BASE_PATH))

# COMMAND ----------

silver_processed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

print("Timestamp Silver:", silver_processed_at)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Funciones auxiliares
# MAGIC
# MAGIC Estas funciones cumplen el mismo rol que en local, pero adaptadas a Spark.
# MAGIC
# MAGIC En Spark usamos `withColumn()` para crear o reemplazar columnas.

# COMMAND ----------

silver_manifest = []


def read_bronze_table(table_name: str):
    path = f"{BRONZE_BASE_PATH}/{table_name}"
    return spark.read.format("delta").load(path)


def save_silver_table(df, table_name: str):
    output_path = f"{SILVER_BASE_PATH}/{table_name}"
    
    (
        df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(output_path)
    )
    
    return output_path


def clean_string_columns(df):
    """
    Limpia columnas string:
    - trim para espacios
    - strings vacíos a null
    - no modifica columnas de metadata
    """
    for field in df.schema.fields:
        col_name = field.name
        
        if col_name.startswith("_"):
            continue
        
        if isinstance(field.dataType, StringType):
            df = df.withColumn(
                col_name,
                F.when(F.trim(F.col(col_name)) == "", F.lit(None))
                 .otherwise(F.trim(F.col(col_name)))
            )
    
    return df


def to_timestamp_columns(df, columns):
    for col_name in columns:
        if col_name in df.columns:
            df = df.withColumn(col_name, F.to_timestamp(F.col(col_name)))
    return df


def to_numeric_columns(df, int_columns=None, double_columns=None):
    int_columns = int_columns or []
    double_columns = double_columns or []
    
    for col_name in int_columns:
        if col_name in df.columns:
            df = df.withColumn(col_name, F.col(col_name).cast(IntegerType()))
    
    for col_name in double_columns:
        if col_name in df.columns:
            df = df.withColumn(col_name, F.col(col_name).cast(DoubleType()))
    
    return df


def add_silver_metadata(df):
    return df.withColumn("_silver_processed_at_utc", F.lit(silver_processed_at))


def register_silver_table(table_name, rows_before, columns_before, df_after, output_path, notes):
    silver_manifest.append({
        "table_name": table_name,
        "rows_before": rows_before,
        "columns_before": columns_before,
        "rows_after": df_after.count(),
        "columns_after": len(df_after.columns),
        "output_path": output_path,
        "transformation_notes": notes,
        "status": "OK"
    })

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Tabla de traducción de categorías
# MAGIC
# MAGIC Partimos con esta tabla porque luego se usará para enriquecer productos.

# COMMAND ----------

table_name = "product_category_name_translation"

translation = read_bronze_table(table_name)
rows_before = translation.count()
columns_before = len(translation.columns)

translation_silver = clean_string_columns(translation)

translation_silver = (
    translation_silver
    .withColumn("product_category_name", F.lower(F.col("product_category_name")))
    .withColumn("product_category_name_english", F.lower(F.col("product_category_name_english")))
)

translation_silver = add_silver_metadata(translation_silver)

output_path = save_silver_table(translation_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    translation_silver,
    output_path,
    "Normalización de textos en tabla de traducción de categorías."
)

display(translation_silver.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Clientes

# COMMAND ----------

table_name = "olist_customers_dataset"

customers = read_bronze_table(table_name)
rows_before = customers.count()
columns_before = len(customers.columns)

customers_silver = clean_string_columns(customers)

customers_silver = to_numeric_columns(
    customers_silver,
    int_columns=["customer_zip_code_prefix"]
)

customers_silver = (
    customers_silver
    .withColumn("customer_city", F.lower(F.col("customer_city")))
    .withColumn("customer_state", F.upper(F.col("customer_state")))
)

customers_silver = add_silver_metadata(customers_silver)

output_path = save_silver_table(customers_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    customers_silver,
    output_path,
    "Normalización de ciudad/estado y conversión de zip_code_prefix a entero."
)

display(customers_silver.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Vendedores

# COMMAND ----------

table_name = "olist_sellers_dataset"

sellers = read_bronze_table(table_name)
rows_before = sellers.count()
columns_before = len(sellers.columns)

sellers_silver = clean_string_columns(sellers)

sellers_silver = to_numeric_columns(
    sellers_silver,
    int_columns=["seller_zip_code_prefix"]
)

sellers_silver = (
    sellers_silver
    .withColumn("seller_city", F.lower(F.col("seller_city")))
    .withColumn("seller_state", F.upper(F.col("seller_state")))
)

sellers_silver = add_silver_metadata(sellers_silver)

output_path = save_silver_table(sellers_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    sellers_silver,
    output_path,
    "Normalización de ciudad/estado y conversión de zip_code_prefix a entero."
)

display(sellers_silver.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Órdenes
# MAGIC
# MAGIC Esta tabla es clave porque contiene el estado de la orden y las fechas del ciclo logístico.

# COMMAND ----------

table_name = "olist_orders_dataset"

orders = read_bronze_table(table_name)
rows_before = orders.count()
columns_before = len(orders.columns)

orders_silver = clean_string_columns(orders)

orders_date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

orders_silver = to_timestamp_columns(orders_silver, orders_date_columns)

orders_silver = orders_silver.withColumn(
    "order_status",
    F.lower(F.col("order_status"))
)

# Variables derivadas de tiempo.
# En Spark convertimos timestamps a segundos con cast("long") y luego pasamos a días.
orders_silver = (
    orders_silver
    .withColumn(
        "approval_time_days",
        (F.col("order_approved_at").cast("long") - F.col("order_purchase_timestamp").cast("long")) / 86400
    )
    .withColumn(
        "carrier_delivery_time_days",
        (F.col("order_delivered_carrier_date").cast("long") - F.col("order_approved_at").cast("long")) / 86400
    )
    .withColumn(
        "customer_delivery_time_days",
        (F.col("order_delivered_customer_date").cast("long") - F.col("order_purchase_timestamp").cast("long")) / 86400
    )
    .withColumn(
        "estimated_delivery_days",
        (F.col("order_estimated_delivery_date").cast("long") - F.col("order_purchase_timestamp").cast("long")) / 86400
    )
    .withColumn(
        "delivery_delay_days",
        (F.col("order_delivered_customer_date").cast("long") - F.col("order_estimated_delivery_date").cast("long")) / 86400
    )
    .withColumn(
        "is_delivered",
        F.col("order_status") == F.lit("delivered")
    )
    .withColumn(
        "is_late",
        F.when(
            F.col("order_delivered_customer_date").isNotNull(),
            F.col("order_delivered_customer_date") > F.col("order_estimated_delivery_date")
        ).otherwise(F.lit(None).cast(BooleanType()))
    )
)

orders_silver = add_silver_metadata(orders_silver)

output_path = save_silver_table(orders_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    orders_silver,
    output_path,
    "Conversión de fechas, normalización de status y creación de variables logísticas."
)

display(orders_silver.limit(5))

# COMMAND ----------

# Validación de nulos de fechas por estado de orden
display(
    orders_silver.groupBy("order_status").agg(
        F.count("order_id").alias("total_orders"),
        F.sum(F.col("order_approved_at").isNull().cast("int")).alias("missing_approved_at"),
        F.sum(F.col("order_delivered_carrier_date").isNull().cast("int")).alias("missing_carrier_date"),
        F.sum(F.col("order_delivered_customer_date").isNull().cast("int")).alias("missing_customer_date")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Ítems de órdenes

# COMMAND ----------

table_name = "olist_order_items_dataset"

order_items = read_bronze_table(table_name)
rows_before = order_items.count()
columns_before = len(order_items.columns)

order_items_silver = clean_string_columns(order_items)

order_items_silver = to_timestamp_columns(
    order_items_silver,
    ["shipping_limit_date"]
)

order_items_silver = to_numeric_columns(
    order_items_silver,
    int_columns=["order_item_id"],
    double_columns=["price", "freight_value"]
)

order_items_silver = add_silver_metadata(order_items_silver)

output_path = save_silver_table(order_items_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    order_items_silver,
    output_path,
    "Conversión de fecha límite de despacho, precio, flete y número de ítem."
)

display(order_items_silver.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Pagos

# COMMAND ----------

table_name = "olist_order_payments_dataset"

payments = read_bronze_table(table_name)
rows_before = payments.count()
columns_before = len(payments.columns)

payments_silver = clean_string_columns(payments)

payments_silver = to_numeric_columns(
    payments_silver,
    int_columns=["payment_sequential", "payment_installments"],
    double_columns=["payment_value"]
)

payments_silver = payments_silver.withColumn(
    "payment_type",
    F.lower(F.col("payment_type"))
)

payments_silver = add_silver_metadata(payments_silver)

output_path = save_silver_table(payments_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    payments_silver,
    output_path,
    "Conversión de columnas numéricas y normalización de payment_type."
)

display(payments_silver.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Reviews

# COMMAND ----------

table_name = "olist_order_reviews_dataset"

reviews = read_bronze_table(table_name)
rows_before = reviews.count()
columns_before = len(reviews.columns)

reviews_silver = clean_string_columns(reviews)

reviews_silver = to_timestamp_columns(
    reviews_silver,
    ["review_creation_date", "review_answer_timestamp"]
)

reviews_silver = to_numeric_columns(
    reviews_silver,
    int_columns=["review_score"]
)

reviews_silver = (
    reviews_silver
    .withColumn("has_review_comment", F.col("review_comment_message").isNotNull())
    .withColumn(
        "review_response_time_days",
        (F.col("review_answer_timestamp").cast("long") - F.col("review_creation_date").cast("long")) / 86400
    )
)

reviews_silver = add_silver_metadata(reviews_silver)

output_path = save_silver_table(reviews_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    reviews_silver,
    output_path,
    "Conversión de fechas, score a entero y creación de variables de comentario/respuesta."
)

display(reviews_silver.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Productos
# MAGIC
# MAGIC Aquí enriquecemos productos con la traducción de categorías.

# COMMAND ----------

table_name = "olist_products_dataset"

products = read_bronze_table(table_name)
rows_before = products.count()
columns_before = len(products.columns)

products_silver = clean_string_columns(products)

products_silver = products_silver.withColumn(
    "product_category_name",
    F.coalesce(F.lower(F.col("product_category_name")), F.lit("unknown"))
)

products_silver = to_numeric_columns(
    products_silver,
    int_columns=[
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm"
    ]
)

products_silver = products_silver.join(
    translation_silver.select(
        "product_category_name",
        "product_category_name_english"
    ),
    on="product_category_name",
    how="left"
)

products_silver = products_silver.withColumn(
    "product_category_name_english",
    F.coalesce(F.col("product_category_name_english"), F.lit("unknown"))
)

products_silver = add_silver_metadata(products_silver)

output_path = save_silver_table(products_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    products_silver,
    output_path,
    "Conversión de atributos numéricos, tratamiento de categoría nula y traducción de categoría."
)

display(products_silver.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Geolocalización
# MAGIC
# MAGIC En Bronze esta tabla tenía muchos duplicados.
# MAGIC En Silver la reducimos a una fila por código postal aproximado.

# COMMAND ----------

table_name = "olist_geolocation_dataset"

geolocation = read_bronze_table(table_name)
rows_before = geolocation.count()
columns_before = len(geolocation.columns)

geolocation_silver = clean_string_columns(geolocation)

geolocation_silver = to_numeric_columns(
    geolocation_silver,
    int_columns=["geolocation_zip_code_prefix"],
    double_columns=["geolocation_lat", "geolocation_lng"]
)

geolocation_silver = (
    geolocation_silver
    .withColumn("geolocation_city", F.lower(F.col("geolocation_city")))
    .withColumn("geolocation_state", F.upper(F.col("geolocation_state")))
)

geolocation_silver = (
    geolocation_silver
    .dropDuplicates()
    .dropna(subset=[
        "geolocation_zip_code_prefix",
        "geolocation_lat",
        "geolocation_lng"
    ])
)

geolocation_silver = (
    geolocation_silver
    .groupBy("geolocation_zip_code_prefix")
    .agg(
        F.avg("geolocation_lat").alias("geolocation_lat"),
        F.avg("geolocation_lng").alias("geolocation_lng"),
        F.first("geolocation_city", ignorenulls=True).alias("geolocation_city"),
        F.first("geolocation_state", ignorenulls=True).alias("geolocation_state"),
        F.count("*").alias("geolocation_records_count")
    )
)

geolocation_silver = add_silver_metadata(geolocation_silver)

output_path = save_silver_table(geolocation_silver, table_name)

register_silver_table(
    table_name,
    rows_before,
    columns_before,
    geolocation_silver,
    output_path,
    "Deduplicación, conversión numérica y agregación a una fila por zip_code_prefix."
)

display(geolocation_silver.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Manifiesto Silver

# COMMAND ----------

silver_manifest_df = spark.createDataFrame(silver_manifest)

display(silver_manifest_df)

# COMMAND ----------

manifest_output_path = f"{SILVER_BASE_PATH}/_silver_manifest"

(
    silver_manifest_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(manifest_output_path)
)

print("Manifiesto Silver guardado en:", manifest_output_path)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Validar tablas Silver generadas

# COMMAND ----------

display(dbutils.fs.ls(SILVER_BASE_PATH))

# COMMAND ----------

orders_check = spark.read.format("delta").load(f"{SILVER_BASE_PATH}/olist_orders_dataset")

display(orders_check.limit(5))
orders_check.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC # Conclusiones
# MAGIC
# MAGIC Se construyó la capa Silver Delta en Databricks.
# MAGIC
# MAGIC ## Transformaciones realizadas
# MAGIC
# MAGIC - Limpieza básica de strings.
# MAGIC - Conversión de fechas.
# MAGIC - Conversión de columnas numéricas.
# MAGIC - Normalización de ciudades, estados, categorías y métodos de pago.
# MAGIC - Creación de variables derivadas para tiempos de entrega.
# MAGIC - Traducción de categorías de productos.
# MAGIC - Agregación de geolocalización por código postal.
# MAGIC - Generación de manifiesto Silver.
# MAGIC
# MAGIC ## Próximo paso
# MAGIC
# MAGIC Construir la capa Gold Delta con tablas analíticas para KPIs, dashboard y Machine Learning.