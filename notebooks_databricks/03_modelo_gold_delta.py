# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Modelo Gold Delta
# MAGIC
# MAGIC Este notebook construye la capa Gold en Databricks usando PySpark y Delta Lake.
# MAGIC
# MAGIC ## Objetivo
# MAGIC - Leer tablas Silver Delta.
# MAGIC - Construir tablas analíticas orientadas a negocio.
# MAGIC - Cuidar la granularidad de los datos para evitar duplicaciones.
# MAGIC - Generar métricas comerciales, logísticas y de satisfacción.
# MAGIC - Crear un dataset Gold para Machine Learning.
# MAGIC
# MAGIC ## Flujo
# MAGIC Silver Delta → Gold Delta

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from datetime import datetime, timezone

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuración de rutas
# MAGIC
# MAGIC Leemos desde Silver y escribimos en Gold.
# MAGIC En este proyecto usamos Volumes para guardar los datos.

# COMMAND ----------

SILVER_BASE_PATH = "/Volumes/workspace/default/olist/silver/olist"
GOLD_BASE_PATH = "/Volumes/workspace/default/olist/gold/olist"

print("SILVER_BASE_PATH:", SILVER_BASE_PATH)
print("GOLD_BASE_PATH:", GOLD_BASE_PATH)

# COMMAND ----------

# Validamos que las tablas Silver existan
display(dbutils.fs.ls(SILVER_BASE_PATH))

# COMMAND ----------

gold_processed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

print("Timestamp Gold:", gold_processed_at)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Funciones auxiliares

# COMMAND ----------

gold_manifest = []


def read_silver_table(table_name: str):
    path = f"{SILVER_BASE_PATH}/{table_name}"
    return spark.read.format("delta").load(path)


def save_gold_table(df, table_name: str):
    output_path = f"{GOLD_BASE_PATH}/{table_name}"
    
    (
        df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(output_path)
    )
    
    return output_path


def add_gold_metadata(df):
    return df.withColumn("_gold_processed_at_utc", F.lit(gold_processed_at))


def register_gold_table(table_name, df, output_path, grain, notes):
    gold_manifest.append({
        "table_name": table_name,
        "rows": df.count(),
        "columns": len(df.columns),
        "grain": grain,
        "output_path": output_path,
        "notes": notes,
        "status": "OK"
    })

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Cargar tablas Silver
# MAGIC
# MAGIC En Gold trabajaremos sobre tablas Silver, no sobre Bronze ni Raw.
# MAGIC Silver ya contiene los datos limpios, tipados y normalizados.

# COMMAND ----------

orders = read_silver_table("olist_orders_dataset")
customers = read_silver_table("olist_customers_dataset")
order_items = read_silver_table("olist_order_items_dataset")
payments = read_silver_table("olist_order_payments_dataset")
reviews = read_silver_table("olist_order_reviews_dataset")
products = read_silver_table("olist_products_dataset")
sellers = read_silver_table("olist_sellers_dataset")
geolocation = read_silver_table("olist_geolocation_dataset")

print("orders:", orders.count(), len(orders.columns))
print("customers:", customers.count(), len(customers.columns))
print("order_items:", order_items.count(), len(order_items.columns))
print("payments:", payments.count(), len(payments.columns))
print("reviews:", reviews.count(), len(reviews.columns))
print("products:", products.count(), len(products.columns))
print("sellers:", sellers.count(), len(sellers.columns))
print("geolocation:", geolocation.count(), len(geolocation.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Agregaciones base por orden
# MAGIC
# MAGIC Antes de crear `gold_order_summary`, necesitamos resumir tablas que pueden tener varias filas por orden.
# MAGIC
# MAGIC Esto evita duplicar montos al hacer joins.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.1 Ítems por orden
# MAGIC
# MAGIC `order_items` está a nivel de producto vendido.
# MAGIC Para unir con órdenes, primero la llevamos a una fila por `order_id`.

# COMMAND ----------

order_items_agg = (
    order_items
    .groupBy("order_id")
    .agg(
        F.count("order_item_id").alias("total_items"),
        F.sum("price").alias("total_product_value"),
        F.sum("freight_value").alias("total_freight_value"),
        F.avg("price").alias("avg_item_price"),
        F.max("price").alias("max_item_price"),
        F.min("price").alias("min_item_price"),
        F.countDistinct("product_id").alias("unique_products"),
        F.countDistinct("seller_id").alias("unique_sellers")
    )
    .withColumn(
        "total_order_value",
        F.col("total_product_value") + F.col("total_freight_value")
    )
)

display(order_items_agg.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.2 Pagos por orden
# MAGIC
# MAGIC Una orden puede tener más de un pago.
# MAGIC Por eso construimos una tabla agregada a nivel `order_id`.

# COMMAND ----------

payments_agg = (
    payments
    .groupBy("order_id")
    .agg(
        F.sum("payment_value").alias("total_payment_value"),
        F.max("payment_installments").alias("max_installments"),
        F.countDistinct("payment_type").alias("payment_methods_count"),
        F.count("payment_sequential").alias("payment_records_count")
    )
)

# Método principal de pago: el de mayor valor pagado dentro de la orden
payment_window = Window.partitionBy("order_id").orderBy(F.col("payment_value").desc_nulls_last())

main_payment_type = (
    payments
    .withColumn("rn", F.row_number().over(payment_window))
    .filter(F.col("rn") == 1)
    .select(
        "order_id",
        F.col("payment_type").alias("main_payment_type")
    )
)

payments_agg = payments_agg.join(
    main_payment_type,
    on="order_id",
    how="left"
)

display(payments_agg.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.3 Reviews por orden
# MAGIC
# MAGIC Aunque la mayoría de las órdenes tiene una review, agregamos de todas formas para mantener una granularidad clara.

# COMMAND ----------

reviews_agg = (
    reviews
    .groupBy("order_id")
    .agg(
        F.round(F.avg("review_score"), 2).alias("review_score"),
        F.count("review_id").alias("review_count"),
        F.max(F.col("has_review_comment").cast("int")).cast("boolean").alias("has_review_comment"),
        F.avg("review_response_time_days").alias("avg_review_response_time_days")
    )
)

display(reviews_agg.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Tabla central Gold: `gold_order_summary`
# MAGIC
# MAGIC Esta será la tabla principal del proyecto.
# MAGIC Su granularidad es:
# MAGIC
# MAGIC **Una fila por orden.**

# COMMAND ----------

gold_order_summary = (
    orders
    .join(
        customers.select(
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state"
        ),
        on="customer_id",
        how="left"
    )
    .join(order_items_agg, on="order_id", how="left")
    .join(payments_agg, on="order_id", how="left")
    .join(reviews_agg, on="order_id", how="left")
)

display(gold_order_summary.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Variables analíticas para `gold_order_summary`

# COMMAND ----------

gold_order_summary = (
    gold_order_summary
    .withColumn("order_purchase_date", F.to_date("order_purchase_timestamp"))
    .withColumn("order_purchase_year", F.year("order_purchase_timestamp"))
    .withColumn("order_purchase_month", F.month("order_purchase_timestamp"))
    .withColumn("order_purchase_year_month", F.date_format("order_purchase_timestamp", "yyyy-MM"))
    .withColumn("is_reviewed", F.col("review_score").isNotNull())
    .withColumn(
        "is_bad_review",
        F.when(F.col("review_score").isNotNull(), F.col("review_score") <= 2)
         .otherwise(F.lit(None).cast("boolean"))
    )
    .withColumn(
        "is_good_review",
        F.when(F.col("review_score").isNotNull(), F.col("review_score") >= 4)
         .otherwise(F.lit(None).cast("boolean"))
    )
    .withColumn(
        "delivery_status",
        F.when(
            (F.col("order_status") == "delivered") & (F.col("is_late") == True),
            F.lit("delivered_late")
        )
        .when(
            (F.col("order_status") == "delivered") & (F.col("is_late") == False),
            F.lit("delivered_on_time")
        )
        .when(
            F.col("order_status") != "delivered",
            F.lit("not_delivered")
        )
        .otherwise(F.lit("unknown"))
    )
)

gold_order_summary = add_gold_metadata(gold_order_summary)

display(gold_order_summary.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Guardar `gold_order_summary`

# COMMAND ----------

output_path = save_gold_table(gold_order_summary, "gold_order_summary")

register_gold_table(
    table_name="gold_order_summary",
    df=gold_order_summary,
    output_path=output_path,
    grain="Una fila por orden",
    notes="Tabla central Gold con información de orden, cliente, pagos, reviews, valores y tiempos de entrega."
)

print("Tabla guardada en:", output_path)
print("Filas:", gold_order_summary.count())
print("Columnas:", len(gold_order_summary.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Ventas por mes

# COMMAND ----------

gold_sales_by_month = (
    gold_order_summary
    .groupBy("order_purchase_year_month")
    .agg(
        F.count("order_id").alias("total_orders"),
        F.sum(F.col("is_delivered").cast("int")).alias("delivered_orders"),
        F.sum("total_product_value").alias("total_product_revenue"),
        F.sum("total_freight_value").alias("total_freight_value"),
        F.sum("total_order_value").alias("total_order_value"),
        F.round(F.avg("total_order_value"), 2).alias("avg_order_value"),
        F.round(F.avg("review_score"), 2).alias("avg_review_score"),
        F.sum(F.when(F.col("is_late") == True, 1).otherwise(0)).alias("late_orders")
    )
    .orderBy("order_purchase_year_month")
)

gold_sales_by_month = add_gold_metadata(gold_sales_by_month)

output_path = save_gold_table(gold_sales_by_month, "gold_sales_by_month")

register_gold_table(
    table_name="gold_sales_by_month",
    df=gold_sales_by_month,
    output_path=output_path,
    grain="Una fila por mes",
    notes="KPIs mensuales de ventas, órdenes, ticket promedio, reviews y atrasos."
)

display(gold_sales_by_month)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Ventas por categoría
# MAGIC
# MAGIC Las categorías viven a nivel producto, por eso esta tabla se construye desde `order_items`.

# COMMAND ----------

items_products_orders = (
    order_items
    .join(
        products.select(
            "product_id",
            "product_category_name",
            "product_category_name_english"
        ),
        on="product_id",
        how="left"
    )
    .join(
        orders.select(
            "order_id",
            "order_status",
            "order_purchase_timestamp",
            "is_delivered",
            "is_late",
            "delivery_delay_days"
        ),
        on="order_id",
        how="left"
    )
    .withColumn("order_purchase_year_month", F.date_format("order_purchase_timestamp", "yyyy-MM"))
)

display(items_products_orders.limit(5))

# COMMAND ----------

gold_sales_by_category = (
    items_products_orders
    .groupBy("product_category_name_english")
    .agg(
        F.count("order_item_id").alias("total_items_sold"),
        F.countDistinct("order_id").alias("total_orders"),
        F.sum("price").alias("total_revenue"),
        F.sum("freight_value").alias("total_freight_value"),
        F.round(F.avg("price"), 2).alias("avg_item_price"),
        F.sum(F.when(F.col("is_late") == True, 1).otherwise(0)).alias("late_items")
    )
    .orderBy(F.col("total_revenue").desc())
)

gold_sales_by_category = add_gold_metadata(gold_sales_by_category)

output_path = save_gold_table(gold_sales_by_category, "gold_sales_by_category")

register_gold_table(
    table_name="gold_sales_by_category",
    df=gold_sales_by_category,
    output_path=output_path,
    grain="Una fila por categoría de producto",
    notes="Ventas, cantidad de productos, órdenes y flete por categoría."
)

display(gold_sales_by_category.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Ventas por estado del cliente

# COMMAND ----------

gold_sales_by_state = (
    gold_order_summary
    .groupBy("customer_state")
    .agg(
        F.count("order_id").alias("total_orders"),
        F.countDistinct("customer_unique_id").alias("total_customers"),
        F.sum("total_product_value").alias("total_product_revenue"),
        F.sum("total_freight_value").alias("total_freight_value"),
        F.sum("total_order_value").alias("total_order_value"),
        F.round(F.avg("total_order_value"), 2).alias("avg_order_value"),
        F.round(F.avg("customer_delivery_time_days"), 2).alias("avg_delivery_time_days"),
        F.round(F.avg("review_score"), 2).alias("avg_review_score"),
        F.sum(F.when(F.col("is_late") == True, 1).otherwise(0)).alias("late_orders")
    )
    .orderBy(F.col("total_order_value").desc())
)

gold_sales_by_state = add_gold_metadata(gold_sales_by_state)

output_path = save_gold_table(gold_sales_by_state, "gold_sales_by_state")

register_gold_table(
    table_name="gold_sales_by_state",
    df=gold_sales_by_state,
    output_path=output_path,
    grain="Una fila por estado del cliente",
    notes="KPIs comerciales, logísticos y de satisfacción por estado."
)

display(gold_sales_by_state.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Desempeño de vendedores
# MAGIC
# MAGIC Aquí cuidamos especialmente la granularidad:
# MAGIC
# MAGIC - Ventas e ítems se calculan a nivel ítem.
# MAGIC - Entregas, atrasos y reviews se calculan a nivel vendedor-orden.

# COMMAND ----------

seller_base = (
    order_items
    .join(
        sellers.select(
            "seller_id",
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state"
        ),
        on="seller_id",
        how="left"
    )
    .join(
        orders.select(
            "order_id",
            "order_status",
            "is_delivered",
            "is_late",
            "customer_delivery_time_days",
            "delivery_delay_days"
        ),
        on="order_id",
        how="left"
    )
    .join(
        reviews_agg.select(
            "order_id",
            "review_score"
        ),
        on="order_id",
        how="left"
    )
)

display(seller_base.limit(5))

# COMMAND ----------

# Métricas comerciales a nivel ítem
seller_sales_metrics = (
    seller_base
    .groupBy("seller_id", "seller_city", "seller_state")
    .agg(
        F.countDistinct("order_id").alias("total_orders"),
        F.count("order_item_id").alias("total_items_sold"),
        F.sum("price").alias("total_revenue"),
        F.sum("freight_value").alias("total_freight_value"),
        F.round(F.avg("price"), 2).alias("avg_item_price")
    )
)

# Métricas logísticas a nivel vendedor-orden
seller_order_base = seller_base.dropDuplicates(["seller_id", "order_id"])

seller_order_metrics = (
    seller_order_base
    .groupBy("seller_id")
    .agg(
        F.sum(F.when(F.col("is_delivered") == True, 1).otherwise(0)).alias("delivered_orders"),
        F.sum(F.when(F.col("is_late") == True, 1).otherwise(0)).alias("late_orders"),
        F.round(F.avg("customer_delivery_time_days"), 2).alias("avg_delivery_time_days"),
        F.round(F.avg("delivery_delay_days"), 2).alias("avg_delay_days"),
        F.round(F.avg("review_score"), 2).alias("avg_review_score")
    )
)

gold_seller_performance = (
    seller_sales_metrics
    .join(seller_order_metrics, on="seller_id", how="left")
    .withColumn(
        "late_rate",
        F.round(
            F.when(F.col("total_orders") > 0, F.col("late_orders") / F.col("total_orders"))
             .otherwise(F.lit(None)),
            4
        )
    )
    .orderBy(F.col("total_revenue").desc())
)

gold_seller_performance = add_gold_metadata(gold_seller_performance)

output_path = save_gold_table(gold_seller_performance, "gold_seller_performance")

register_gold_table(
    table_name="gold_seller_performance",
    df=gold_seller_performance,
    output_path=output_path,
    grain="Una fila por vendedor",
    notes="Métricas comerciales a nivel ítem y métricas logísticas/satisfacción a nivel orden por vendedor."
)

display(gold_seller_performance.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Desempeño logístico

# COMMAND ----------

delivery_orders = gold_order_summary.filter(F.col("order_status") == "delivered")

gold_delivery_performance = (
    delivery_orders
    .groupBy("delivery_status")
    .agg(
        F.count("order_id").alias("total_orders"),
        F.round(F.avg("customer_delivery_time_days"), 2).alias("avg_delivery_time_days"),
        F.round(F.avg("estimated_delivery_days"), 2).alias("avg_estimated_delivery_days"),
        F.round(F.avg("delivery_delay_days"), 2).alias("avg_delay_days"),
        F.round(F.avg("review_score"), 2).alias("avg_review_score"),
        F.sum("total_order_value").alias("total_order_value")
    )
)

gold_delivery_performance = add_gold_metadata(gold_delivery_performance)

output_path = save_gold_table(gold_delivery_performance, "gold_delivery_performance")

register_gold_table(
    table_name="gold_delivery_performance",
    df=gold_delivery_performance,
    output_path=output_path,
    grain="Una fila por estado logístico de entrega",
    notes="Comparación entre órdenes entregadas a tiempo y atrasadas."
)

display(gold_delivery_performance)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Satisfacción del cliente

# COMMAND ----------

gold_customer_satisfaction_base = (
    gold_order_summary
    .filter(F.col("review_score").isNotNull())
    .withColumn(
        "review_group",
        F.when(F.col("review_score") <= 2, F.lit("bad_review"))
         .when(F.col("review_score") == 3, F.lit("neutral_review"))
         .when(F.col("review_score") >= 4, F.lit("good_review"))
         .otherwise(F.lit("unknown"))
    )
)

gold_customer_satisfaction = (
    gold_customer_satisfaction_base
    .groupBy("review_group")
    .agg(
        F.count("order_id").alias("total_orders"),
        F.round(F.avg("total_order_value"), 2).alias("avg_order_value"),
        F.round(F.avg("customer_delivery_time_days"), 2).alias("avg_delivery_time_days"),
        F.round(F.avg("delivery_delay_days"), 2).alias("avg_delay_days"),
        F.sum(F.when(F.col("is_late") == True, 1).otherwise(0)).alias("late_orders"),
        F.round(F.avg("total_items"), 2).alias("avg_items_per_order"),
        F.round(F.avg("total_freight_value"), 2).alias("avg_freight_value")
    )
)

gold_customer_satisfaction = add_gold_metadata(gold_customer_satisfaction)

output_path = save_gold_table(gold_customer_satisfaction, "gold_customer_satisfaction")

register_gold_table(
    table_name="gold_customer_satisfaction",
    df=gold_customer_satisfaction,
    output_path=output_path,
    grain="Una fila por grupo de satisfacción",
    notes="Comparación de métricas comerciales y logísticas según nivel de satisfacción."
)

display(gold_customer_satisfaction)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Dataset Gold para Machine Learning
# MAGIC
# MAGIC Objetivo futuro:
# MAGIC
# MAGIC **Predecir si una orden tendrá mala evaluación del cliente.**
# MAGIC
# MAGIC Variable objetivo:
# MAGIC
# MAGIC - `1`: mala review, review_score <= 2
# MAGIC - `0`: buena review, review_score >= 4
# MAGIC
# MAGIC Se excluyen reviews neutras para construir una clasificación binaria inicial más clara.

# COMMAND ----------

gold_ml_customer_satisfaction = (
    gold_order_summary
    .filter(F.col("review_score").isNotNull())
    .filter(F.col("review_score").isin([1, 2, 4, 5]))
    .withColumn(
        "target_bad_review",
        F.when(F.col("review_score") <= 2, F.lit(1)).otherwise(F.lit(0))
    )
)

ml_columns = [
    "order_id",
    "target_bad_review",
    "review_score",
    "order_status",
    "order_purchase_year",
    "order_purchase_month",
    "customer_state",
    "customer_city",
    "total_items",
    "unique_products",
    "unique_sellers",
    "total_product_value",
    "total_freight_value",
    "total_order_value",
    "total_payment_value",
    "max_installments",
    "payment_methods_count",
    "main_payment_type",
    "approval_time_days",
    "carrier_delivery_time_days",
    "customer_delivery_time_days",
    "estimated_delivery_days",
    "delivery_delay_days",
    "is_late"
]

gold_ml_customer_satisfaction = gold_ml_customer_satisfaction.select(*ml_columns)

gold_ml_customer_satisfaction = add_gold_metadata(gold_ml_customer_satisfaction)

output_path = save_gold_table(
    gold_ml_customer_satisfaction,
    "gold_ml_customer_satisfaction"
)

register_gold_table(
    table_name="gold_ml_customer_satisfaction",
    df=gold_ml_customer_satisfaction,
    output_path=output_path,
    grain="Una fila por orden con review válida para clasificación",
    notes="Dataset preparado para modelo de clasificación de mala satisfacción del cliente."
)

display(gold_ml_customer_satisfaction.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15. Balance de la variable objetivo

# COMMAND ----------

target_distribution = (
    gold_ml_customer_satisfaction
    .groupBy("target_bad_review")
    .agg(F.count("*").alias("total_orders"))
    .withColumn(
        "percentage",
        F.round(
            F.col("total_orders") / F.sum("total_orders").over(Window.partitionBy()) * 100,
            2
        )
    )
    .orderBy("target_bad_review")
)

display(target_distribution)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 16. Manifiesto Gold

# COMMAND ----------

gold_manifest_df = spark.createDataFrame(gold_manifest)

display(gold_manifest_df)

# COMMAND ----------

manifest_output_path = f"{GOLD_BASE_PATH}/_gold_manifest"

(
    gold_manifest_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(manifest_output_path)
)

print("Manifiesto Gold guardado en:", manifest_output_path)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 17. Validar tablas Gold generadas

# COMMAND ----------

display(dbutils.fs.ls(GOLD_BASE_PATH))

# COMMAND ----------

orders_gold_check = spark.read.format("delta").load(f"{GOLD_BASE_PATH}/gold_order_summary")

display(orders_gold_check.limit(5))
orders_gold_check.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 18. Primeras consultas de negocio

# COMMAND ----------

display(
    gold_sales_by_category.select(
        "product_category_name_english",
        "total_revenue",
        "total_orders",
        "total_items_sold",
        "avg_item_price"
    ).limit(10)
)

# COMMAND ----------

display(
    gold_sales_by_state.select(
        "customer_state",
        "total_orders",
        "total_customers",
        "total_order_value",
        "avg_order_value",
        "avg_review_score"
    ).limit(10)
)

# COMMAND ----------

display(
    gold_seller_performance.select(
        "seller_id",
        "seller_city",
        "seller_state",
        "total_orders",
        "total_revenue",
        "late_rate",
        "avg_review_score"
    ).limit(10)
)

# COMMAND ----------

display(gold_customer_satisfaction)

# COMMAND ----------

# MAGIC %md
# MAGIC # Conclusiones
# MAGIC
# MAGIC Se construyó la capa Gold Delta en Databricks.
# MAGIC
# MAGIC ## Tablas generadas
# MAGIC
# MAGIC - `gold_order_summary`
# MAGIC - `gold_sales_by_month`
# MAGIC - `gold_sales_by_category`
# MAGIC - `gold_sales_by_state`
# MAGIC - `gold_seller_performance`
# MAGIC - `gold_delivery_performance`
# MAGIC - `gold_customer_satisfaction`
# MAGIC - `gold_ml_customer_satisfaction`
# MAGIC - `_gold_manifest`
# MAGIC
# MAGIC ## Decisiones técnicas
# MAGIC
# MAGIC - Se cuidó la granularidad antes de realizar joins.
# MAGIC - `order_items`, `payments` y `reviews` fueron agregadas previamente a nivel `order_id`.
# MAGIC - Las métricas de vendedores separan cálculos a nivel ítem y a nivel vendedor-orden.
# MAGIC - Se creó una tabla central a nivel orden para análisis general.
# MAGIC - Se creó un dataset Gold para Machine Learning.
# MAGIC
# MAGIC ## Próximo paso
# MAGIC
# MAGIC Registrar tablas para consulta SQL en Databricks y construir primeras visualizaciones/KPIs.