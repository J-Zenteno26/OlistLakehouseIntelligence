# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - ML Baseline: Customer Satisfaction
# MAGIC
# MAGIC Este notebook entrena un modelo baseline para predecir si una orden tendrá una mala evaluación del cliente.
# MAGIC
# MAGIC ## Objetivo
# MAGIC - Usar la tabla Gold `gold_ml_customer_satisfaction`.
# MAGIC - Preparar variables numéricas y categóricas.
# MAGIC - Entrenar un modelo de clasificación binaria.
# MAGIC - Evaluar métricas más útiles que accuracy.
# MAGIC - Guardar predicciones y métricas para análisis posterior.
# MAGIC
# MAGIC ## Variable objetivo
# MAGIC
# MAGIC `target_bad_review`
# MAGIC
# MAGIC - `1`: mala review
# MAGIC - `0`: buena review

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from datetime import datetime, timezone

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Cargar dataset ML
# MAGIC
# MAGIC Usamos la tabla Gold preparada previamente.
# MAGIC Esta tabla ya tiene una fila por orden y una variable objetivo binaria.

# COMMAND ----------

df = spark.table("workspace.default.gold_ml_customer_satisfaction")

print("Filas:", df.count())
print("Columnas:", len(df.columns))

display(df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Revisar distribución del target
# MAGIC
# MAGIC Antes de entrenar, revisamos si el problema está desbalanceado.
# MAGIC Esto es importante porque si hay muchas más buenas reviews que malas reviews, accuracy puede ser engañosa.

# COMMAND ----------

target_distribution = (
    df.groupBy("target_bad_review")
    .agg(F.count("*").alias("total_orders"))
    .withColumn(
        "percentage",
        F.round(F.col("total_orders") / F.sum("total_orders").over() * 100, 2)
    )
    .orderBy("target_bad_review")
)

display(target_distribution)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Definir variables
# MAGIC
# MAGIC No usaremos `review_score` como feature porque está directamente relacionado con el target.
# MAGIC Tampoco usaremos `order_id` como feature porque es solo un identificador.
# MAGIC
# MAGIC Este baseline predice la mala review usando datos comerciales, logísticos, ubicación y pago.

# COMMAND ----------

label_col = "target_bad_review"

categorical_cols = [
    "order_status",
    "customer_state",
    "customer_city",
    "main_payment_type"
]

numeric_cols = [
    "order_purchase_year",
    "order_purchase_month",
    "total_items",
    "unique_products",
    "unique_sellers",
    "total_product_value",
    "total_freight_value",
    "total_order_value",
    "total_payment_value",
    "max_installments",
    "payment_methods_count",
    "approval_time_days",
    "carrier_delivery_time_days",
    "customer_delivery_time_days",
    "estimated_delivery_days",
    "delivery_delay_days",
    "is_late_num"
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Preparar columnas para modelamiento
# MAGIC
# MAGIC Spark ML necesita:
# MAGIC
# MAGIC - `label`: variable objetivo numérica.
# MAGIC - `features`: vector con variables predictoras.
# MAGIC
# MAGIC También convertimos `is_late` a número para que pueda entrar al modelo.

# COMMAND ----------

df_ml = (
    df
    .withColumn("label", F.col(label_col).cast("double"))
    .withColumn(
        "is_late_num",
        F.when(F.col("is_late") == True, F.lit(1.0))
         .when(F.col("is_late") == False, F.lit(0.0))
         .otherwise(F.lit(0.0))
    )
)

# Asegurar tipos numéricos
for col_name in numeric_cols:
    df_ml = df_ml.withColumn(col_name, F.col(col_name).cast("double"))

# Asegurar categóricas como string
for col_name in categorical_cols:
    df_ml = df_ml.withColumn(col_name, F.col(col_name).cast("string"))

# Tratamiento simple de nulos para baseline
df_ml = df_ml.fillna("unknown", subset=categorical_cols)
df_ml = df_ml.fillna(0, subset=numeric_cols)

# Selección final
model_cols = ["order_id", "review_score", "label"] + categorical_cols + numeric_cols

df_ml = df_ml.select(*model_cols)

display(df_ml.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Train / test split
# MAGIC
# MAGIC Separamos datos para entrenar y evaluar.
# MAGIC
# MAGIC - Train: 80%
# MAGIC - Test: 20%

# COMMAND ----------

train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)

print("Train:", train_df.count())
print("Test:", test_df.count())

display(
    train_df.groupBy("label")
    .agg(F.count("*").alias("train_count"))
    .orderBy("label")
)

display(
    test_df.groupBy("label")
    .agg(F.count("*").alias("test_count"))
    .orderBy("label")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Crear pesos de clase
# MAGIC
# MAGIC Como las malas reviews son minoría, usamos pesos de clase.
# MAGIC Esto ayuda a que el modelo no ignore la clase minoritaria.

# COMMAND ----------

class_counts = {
    row["label"]: row["count"]
    for row in train_df.groupBy("label").count().collect()
}

total_train = sum(class_counts.values())

weight_good = total_train / (2 * class_counts.get(0.0, 1))
weight_bad = total_train / (2 * class_counts.get(1.0, 1))

print("Peso clase buena review:", weight_good)
print("Peso clase mala review:", weight_bad)

train_df = train_df.withColumn(
    "class_weight",
    F.when(F.col("label") == 1.0, F.lit(weight_bad))
     .otherwise(F.lit(weight_good))
)

test_df = test_df.withColumn("class_weight", F.lit(1.0))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Pipeline de ML
# MAGIC
# MAGIC El pipeline realiza:
# MAGIC
# MAGIC 1. Indexación de variables categóricas.
# MAGIC 2. One-hot encoding.
# MAGIC 3. Ensamble de variables en un vector `features_raw`.
# MAGIC 4. Escalado de variables.
# MAGIC 5. Entrenamiento de Logistic Regression.
# MAGIC
# MAGIC Logistic Regression funciona bien como baseline porque es simple, rápida e interpretable. Spark ML incluye Logistic Regression para clasificación binaria. :contentReference[oaicite:1]{index=1}

# COMMAND ----------

indexers = [
    StringIndexer(
        inputCol=col_name,
        outputCol=f"{col_name}_idx",
        handleInvalid="keep"
    )
    for col_name in categorical_cols
]

encoder = OneHotEncoder(
    inputCols=[f"{col_name}_idx" for col_name in categorical_cols],
    outputCols=[f"{col_name}_ohe" for col_name in categorical_cols],
    handleInvalid="keep"
)

feature_cols = numeric_cols + [f"{col_name}_ohe" for col_name in categorical_cols]

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features_raw",
    handleInvalid="keep"
)

scaler = StandardScaler(
    inputCol="features_raw",
    outputCol="features",
    withMean=False,
    withStd=True
)

lr = LogisticRegression(
    labelCol="label",
    featuresCol="features",
    weightCol="class_weight",
    maxIter=50,
    regParam=0.01,
    elasticNetParam=0.0
)

pipeline = Pipeline(
    stages=indexers + [encoder, assembler, scaler, lr]
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Entrenar modelo

# COMMAND ----------

model = pipeline.fit(train_df)

print("Modelo entrenado correctamente.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Generar predicciones

# COMMAND ----------

predictions = model.transform(test_df)

predictions_for_review = (
    predictions
    .withColumn("probability_bad_review", vector_to_array(F.col("probability"))[1])
    .select(
        "order_id",
        "label",
        "prediction",
        "probability_bad_review",
        "review_score",
        "order_status",
        "customer_state",
        "main_payment_type",
        "total_order_value",
        "customer_delivery_time_days",
        "delivery_delay_days",
        "is_late_num"
    )
)

display(
    predictions_for_review
    .orderBy(F.desc("probability_bad_review"))
    .limit(20)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Evaluar modelo
# MAGIC
# MAGIC Debido al desbalance de clases, no miramos solo accuracy.
# MAGIC Revisamos:
# MAGIC
# MAGIC - ROC-AUC
# MAGIC - PR-AUC
# MAGIC - Accuracy
# MAGIC - Precision
# MAGIC - Recall
# MAGIC - F1-score
# MAGIC - Matriz de confusión

# COMMAND ----------

binary_evaluator_roc = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

binary_evaluator_pr = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

multi_accuracy = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

multi_f1 = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

multi_precision = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedPrecision"
)

multi_recall = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedRecall"
)

auc_roc = binary_evaluator_roc.evaluate(predictions)
auc_pr = binary_evaluator_pr.evaluate(predictions)
accuracy = multi_accuracy.evaluate(predictions)
f1 = multi_f1.evaluate(predictions)
weighted_precision = multi_precision.evaluate(predictions)
weighted_recall = multi_recall.evaluate(predictions)

metrics = [
    {"metric": "area_under_roc", "value": float(auc_roc)},
    {"metric": "area_under_pr", "value": float(auc_pr)},
    {"metric": "accuracy", "value": float(accuracy)},
    {"metric": "weighted_precision", "value": float(weighted_precision)},
    {"metric": "weighted_recall", "value": float(weighted_recall)},
    {"metric": "f1_score", "value": float(f1)}
]

metrics_df = spark.createDataFrame(metrics)

display(metrics_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Matriz de confusión

# COMMAND ----------

confusion_matrix = (
    predictions
    .groupBy("label", "prediction")
    .agg(F.count("*").alias("count"))
    .orderBy("label", "prediction")
)

display(confusion_matrix)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Métricas específicas para la clase mala review
# MAGIC
# MAGIC Nos interesa especialmente la clase `1`, porque representa la mala experiencia.
# MAGIC
# MAGIC En problemas desbalanceados, recall de la clase minoritaria suele ser más importante que accuracy.

# COMMAND ----------

counts = predictions.select(
    F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("tp"),
    F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 1.0), 1).otherwise(0)).alias("fp"),
    F.sum(F.when((F.col("label") == 0.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("tn"),
    F.sum(F.when((F.col("label") == 1.0) & (F.col("prediction") == 0.0), 1).otherwise(0)).alias("fn")
).collect()[0].asDict()

tp = counts["tp"]
fp = counts["fp"]
tn = counts["tn"]
fn = counts["fn"]

positive_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
positive_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
positive_f1 = (
    2 * positive_precision * positive_recall / (positive_precision + positive_recall)
    if (positive_precision + positive_recall) > 0
    else 0
)

positive_class_metrics = [
    {"metric": "true_positive", "value": float(tp)},
    {"metric": "false_positive", "value": float(fp)},
    {"metric": "true_negative", "value": float(tn)},
    {"metric": "false_negative", "value": float(fn)},
    {"metric": "precision_bad_review", "value": float(positive_precision)},
    {"metric": "recall_bad_review", "value": float(positive_recall)},
    {"metric": "f1_bad_review", "value": float(positive_f1)}
]

positive_class_metrics_df = spark.createDataFrame(positive_class_metrics)

display(positive_class_metrics_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Guardar métricas y predicciones
# MAGIC
# MAGIC Guardamos resultados para documentar el baseline y compararlo con modelos futuros.

# COMMAND ----------

run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

metrics_output = (
    metrics_df
    .unionByName(positive_class_metrics_df)
    .withColumn("model_name", F.lit("logistic_regression_baseline"))
    .withColumn("run_timestamp_utc", F.lit(run_timestamp))
)

(
    metrics_output.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable("workspace.default.ml_baseline_customer_satisfaction_metrics")
)

(
    predictions_for_review.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable("workspace.default.ml_baseline_customer_satisfaction_predictions")
)

print("Métricas guardadas en workspace.default.ml_baseline_customer_satisfaction_metrics")
print("Predicciones guardadas en workspace.default.ml_baseline_customer_satisfaction_predictions")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Revisar métricas guardadas

# COMMAND ----------

display(
    spark.table("workspace.default.ml_baseline_customer_satisfaction_metrics")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15. Interpretación inicial
# MAGIC
# MAGIC Esta sección no busca declarar el modelo como final.
# MAGIC El objetivo es tener un punto de partida medible.
# MAGIC
# MAGIC ## Preguntas para interpretar
# MAGIC
# MAGIC - ¿El modelo detecta razonablemente las malas reviews?
# MAGIC - ¿El recall de la clase mala review es suficiente?
# MAGIC - ¿Hay demasiados falsos positivos?
# MAGIC - ¿ROC-AUC y PR-AUC muestran capacidad predictiva real?
# MAGIC - ¿Qué variables podrían mejorarse o eliminarse?
# MAGIC
# MAGIC ## Próximas mejoras
# MAGIC
# MAGIC - Comparar contra Random Forest.
# MAGIC - Ajustar threshold de clasificación.
# MAGIC - Crear una versión pre-delivery sin variables posteriores a la entrega.
# MAGIC - Probar balanceo adicional.
# MAGIC - Registrar experimentos con MLflow.
# MAGIC
# MAGIC # Conclusión
# MAGIC
# MAGIC Se entrenó un modelo baseline de clasificación binaria para predecir mala satisfacción del cliente usando la tabla Gold ML.
# MAGIC Este modelo sirve como punto inicial para futuras iteraciones de Machine Learning.