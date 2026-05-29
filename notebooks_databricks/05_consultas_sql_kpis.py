# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Consultas SQL y KPIs
# MAGIC
# MAGIC Este notebook construye consultas SQL sobre las tablas Gold registradas en Unity Catalog.
# MAGIC
# MAGIC ## Objetivo
# MAGIC - Validar que las tablas Gold sean consultables con SQL.
# MAGIC - Crear KPIs generales del negocio.
# MAGIC - Analizar ventas, clientes, categorías, vendedores, logística y satisfacción.
# MAGIC - Preparar consultas base para dashboard.
# MAGIC
# MAGIC ## Fuente
# MAGIC Tablas Gold:
# MAGIC
# MAGIC - `workspace.default.gold_order_summary`
# MAGIC - `workspace.default.gold_sales_by_month`
# MAGIC - `workspace.default.gold_sales_by_category`
# MAGIC - `workspace.default.gold_sales_by_state`
# MAGIC - `workspace.default.gold_seller_performance`
# MAGIC - `workspace.default.gold_delivery_performance`
# MAGIC - `workspace.default.gold_customer_satisfaction`
# MAGIC - `workspace.default.gold_ml_customer_satisfaction`

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuración SQL
# MAGIC
# MAGIC Usamos el catálogo `workspace` y el esquema `default`, donde registramos las tablas Gold.

# COMMAND ----------

CATALOG_NAME = "workspace"
SCHEMA_NAME = "default"

spark.sql(f"USE CATALOG {CATALOG_NAME}")
spark.sql(f"USE SCHEMA {SCHEMA_NAME}")

print(f"Usando catálogo: {CATALOG_NAME}")
print(f"Usando esquema: {SCHEMA_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Validar tablas disponibles
# MAGIC
# MAGIC Antes de consultar, revisamos que las tablas Gold estén registradas.

# COMMAND ----------

display(spark.sql("""
SHOW TABLES IN workspace.default
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. KPI general del negocio
# MAGIC
# MAGIC Esta consulta resume el estado global del dataset:
# MAGIC
# MAGIC - órdenes totales
# MAGIC - órdenes entregadas
# MAGIC - clientes únicos
# MAGIC - ingresos estimados
# MAGIC - ticket promedio
# MAGIC - review promedio
# MAGIC - tasa de atraso
# MAGIC - tasa de mala review

# COMMAND ----------

kpi_general = spark.sql("""
SELECT
    COUNT(DISTINCT order_id) AS total_orders,
    COUNT(DISTINCT customer_unique_id) AS total_customers,

    SUM(CASE WHEN is_delivered = true THEN 1 ELSE 0 END) AS delivered_orders,

    ROUND(SUM(total_product_value), 2) AS total_product_revenue,
    ROUND(SUM(total_freight_value), 2) AS total_freight_value,
    ROUND(SUM(total_order_value), 2) AS total_order_value,

    ROUND(AVG(total_order_value), 2) AS avg_order_value,
    ROUND(AVG(review_score), 2) AS avg_review_score,

    ROUND(
        SUM(CASE WHEN is_late = true THEN 1 ELSE 0 END) / COUNT(DISTINCT order_id) * 100,
        2
    ) AS late_rate_pct,

    ROUND(
        SUM(CASE WHEN is_bad_review = true THEN 1 ELSE 0 END) / 
        SUM(CASE WHEN is_reviewed = true THEN 1 ELSE 0 END) * 100,
        2
    ) AS bad_review_rate_pct

FROM workspace.default.gold_order_summary
""")

display(kpi_general)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Evolución mensual de ventas
# MAGIC
# MAGIC Esta consulta sirve para un gráfico de línea o barras por mes.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Cómo evolucionan las ventas, órdenes y reviews a través del tiempo?**

# COMMAND ----------

sales_by_month = spark.sql("""
SELECT
    order_purchase_year_month,
    total_orders,
    delivered_orders,
    ROUND(total_product_revenue, 2) AS total_product_revenue,
    ROUND(total_freight_value, 2) AS total_freight_value,
    ROUND(total_order_value, 2) AS total_order_value,
    avg_order_value,
    avg_review_score,
    late_orders
FROM workspace.default.gold_sales_by_month
ORDER BY order_purchase_year_month
""")

display(sales_by_month)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Top 10 categorías por ingresos
# MAGIC
# MAGIC Esta consulta muestra qué categorías concentran más ventas.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Qué categorías generan mayor valor comercial?**

# COMMAND ----------

top_categories = spark.sql("""
SELECT
    product_category_name_english,
    total_orders,
    total_items_sold,
    ROUND(total_revenue, 2) AS total_revenue,
    ROUND(total_freight_value, 2) AS total_freight_value,
    avg_item_price,
    late_items
FROM workspace.default.gold_sales_by_category
ORDER BY total_revenue DESC
LIMIT 10
""")

display(top_categories)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Estados con mayores ingresos
# MAGIC
# MAGIC Esta consulta permite analizar distribución geográfica.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Qué estados concentran más clientes, órdenes e ingresos?**

# COMMAND ----------

sales_by_state = spark.sql("""
SELECT
    customer_state,
    total_orders,
    total_customers,
    ROUND(total_product_revenue, 2) AS total_product_revenue,
    ROUND(total_freight_value, 2) AS total_freight_value,
    ROUND(total_order_value, 2) AS total_order_value,
    avg_order_value,
    avg_delivery_time_days,
    avg_review_score,
    late_orders
FROM workspace.default.gold_sales_by_state
ORDER BY total_order_value DESC
""")

display(sales_by_state)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Top 10 vendedores por ingresos
# MAGIC
# MAGIC Esta consulta evalúa desempeño comercial y logístico de vendedores.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Qué vendedores generan más ingresos y cómo se comportan en atraso y satisfacción?**

# COMMAND ----------

top_sellers = spark.sql("""
SELECT
    seller_id,
    seller_city,
    seller_state,
    total_orders,
    total_items_sold,
    ROUND(total_revenue, 2) AS total_revenue,
    ROUND(total_freight_value, 2) AS total_freight_value,
    avg_item_price,
    delivered_orders,
    late_orders,
    ROUND(late_rate * 100, 2) AS late_rate_pct,
    avg_delivery_time_days,
    avg_delay_days,
    avg_review_score
FROM workspace.default.gold_seller_performance
ORDER BY total_revenue DESC
LIMIT 10
""")

display(top_sellers)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Vendedores con mayor tasa de atraso
# MAGIC
# MAGIC Para evitar ruido, filtramos vendedores con al menos 50 órdenes.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Qué vendedores tienen mayor riesgo logístico?**

# COMMAND ----------

seller_late_risk = spark.sql("""
SELECT
    seller_id,
    seller_city,
    seller_state,
    total_orders,
    late_orders,
    ROUND(late_rate * 100, 2) AS late_rate_pct,
    avg_delivery_time_days,
    avg_delay_days,
    avg_review_score,
    ROUND(total_revenue, 2) AS total_revenue
FROM workspace.default.gold_seller_performance
WHERE total_orders >= 50
ORDER BY late_rate DESC
LIMIT 15
""")

display(seller_late_risk)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Desempeño logístico general
# MAGIC
# MAGIC Esta consulta compara órdenes entregadas a tiempo versus atrasadas.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Cómo cambia la satisfacción del cliente según el estado logístico?**

# COMMAND ----------

delivery_performance = spark.sql("""
SELECT
    delivery_status,
    total_orders,
    avg_delivery_time_days,
    avg_estimated_delivery_days,
    avg_delay_days,
    avg_review_score,
    ROUND(total_order_value, 2) AS total_order_value
FROM workspace.default.gold_delivery_performance
ORDER BY total_orders DESC
""")

display(delivery_performance)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Satisfacción del cliente
# MAGIC
# MAGIC Esta consulta compara grupos de review.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Qué diferencias existen entre malas, neutras y buenas reviews?**

# COMMAND ----------

customer_satisfaction = spark.sql("""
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
ORDER BY
    CASE
        WHEN review_group = 'bad_review' THEN 1
        WHEN review_group = 'neutral_review' THEN 2
        WHEN review_group = 'good_review' THEN 3
        ELSE 4
    END
""")

display(customer_satisfaction)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Relación entre atraso y review
# MAGIC
# MAGIC Esta consulta trabaja directamente sobre `gold_order_summary`.
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Las órdenes atrasadas tienen peor evaluación promedio?**

# COMMAND ----------

late_vs_review = spark.sql("""
SELECT
    CASE
        WHEN is_late = true THEN 'late'
        WHEN is_late = false THEN 'on_time_or_early'
        ELSE 'unknown'
    END AS delivery_group,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(AVG(customer_delivery_time_days), 2) AS avg_delivery_time_days,
    ROUND(AVG(delivery_delay_days), 2) AS avg_delay_days,
    ROUND(AVG(total_order_value), 2) AS avg_order_value
FROM workspace.default.gold_order_summary
WHERE order_status = 'delivered'
GROUP BY
    CASE
        WHEN is_late = true THEN 'late'
        WHEN is_late = false THEN 'on_time_or_early'
        ELSE 'unknown'
    END
ORDER BY total_orders DESC
""")

display(late_vs_review)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Métodos de pago y comportamiento comercial
# MAGIC
# MAGIC Pregunta de negocio:
# MAGIC
# MAGIC **¿Existen diferencias de ticket, cuotas o satisfacción según el método de pago principal?**

# COMMAND ----------

payment_behavior = spark.sql("""
SELECT
    main_payment_type,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(SUM(total_order_value), 2) AS total_order_value,
    ROUND(AVG(total_order_value), 2) AS avg_order_value,
    ROUND(AVG(max_installments), 2) AS avg_installments,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(
        SUM(CASE WHEN is_bad_review = true THEN 1 ELSE 0 END) /
        SUM(CASE WHEN is_reviewed = true THEN 1 ELSE 0 END) * 100,
        2
    ) AS bad_review_rate_pct
FROM workspace.default.gold_order_summary
WHERE main_payment_type IS NOT NULL
GROUP BY main_payment_type
ORDER BY total_orders DESC
""")

display(payment_behavior)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Preparación del dataset ML
# MAGIC
# MAGIC Esta consulta revisa el balance de la variable objetivo.
# MAGIC
# MAGIC Pregunta:
# MAGIC
# MAGIC **¿Qué tan desbalanceado está el problema de clasificación?**

# COMMAND ----------

ml_target_balance = spark.sql("""
SELECT
    target_bad_review,
    COUNT(*) AS total_orders,
    ROUND(
        COUNT(*) / SUM(COUNT(*)) OVER () * 100,
        2
    ) AS percentage
FROM workspace.default.gold_ml_customer_satisfaction
GROUP BY target_bad_review
ORDER BY target_bad_review
""")

display(ml_target_balance)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Vista previa de variables ML
# MAGIC
# MAGIC Esto nos ayuda a revisar qué columnas estarán disponibles para el futuro modelo.

# COMMAND ----------

ml_preview = spark.sql("""
SELECT
    order_id,
    target_bad_review,
    review_score,
    order_status,
    customer_state,
    total_items,
    unique_products,
    unique_sellers,
    total_product_value,
    total_freight_value,
    total_order_value,
    main_payment_type,
    customer_delivery_time_days,
    delivery_delay_days,
    is_late
FROM workspace.default.gold_ml_customer_satisfaction
LIMIT 20
""")

display(ml_preview)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15. Crear vistas temporales para dashboard
# MAGIC
# MAGIC Estas vistas viven durante la sesión del notebook.
# MAGIC Sirven para organizar consultas que podrían convertirse en visualizaciones.

# COMMAND ----------

kpi_general.createOrReplaceTempView("vw_kpi_general")
sales_by_month.createOrReplaceTempView("vw_sales_by_month")
top_categories.createOrReplaceTempView("vw_top_categories")
sales_by_state.createOrReplaceTempView("vw_sales_by_state")
top_sellers.createOrReplaceTempView("vw_top_sellers")
delivery_performance.createOrReplaceTempView("vw_delivery_performance")
customer_satisfaction.createOrReplaceTempView("vw_customer_satisfaction")
ml_target_balance.createOrReplaceTempView("vw_ml_target_balance")

print("Vistas temporales creadas correctamente.")

# COMMAND ----------

# MAGIC %md
# MAGIC # Conclusiones
# MAGIC
# MAGIC Se construyeron consultas SQL para analizar las tablas Gold del proyecto.
# MAGIC
# MAGIC ## KPIs generados
# MAGIC
# MAGIC - Total de órdenes
# MAGIC - Total de clientes únicos
# MAGIC - Ingresos por productos
# MAGIC - Valor total de flete
# MAGIC - Ticket promedio
# MAGIC - Score promedio de review
# MAGIC - Tasa de atraso
# MAGIC - Tasa de mala review
# MAGIC
# MAGIC ## Análisis construidos
# MAGIC
# MAGIC - Evolución mensual de ventas
# MAGIC - Top categorías por ingresos
# MAGIC - Ventas por estado
# MAGIC - Desempeño de vendedores
# MAGIC - Riesgo logístico por vendedor
# MAGIC - Relación entre atraso y satisfacción
# MAGIC - Comportamiento por método de pago
# MAGIC - Balance del dataset ML
# MAGIC
# MAGIC ## Próximo paso
# MAGIC
# MAGIC Crear visualizaciones y dashboard en Databricks usando estas consultas.