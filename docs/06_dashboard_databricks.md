# 06 - Databricks Dashboard

## Dashboard

**Olist Lakehouse Intelligence Dashboard**

Dashboard construido en Databricks AI/BI a partir de tablas Gold Delta generadas por el pipeline Lakehouse.

## Objetivo

Visualizar indicadores comerciales, logísticos y de satisfacción del cliente a partir de datos procesados en las capas Bronze, Silver y Gold.

## Fuente de datos

Las visualizaciones utilizan tablas Gold registradas en Unity Catalog:

- `workspace.default.gold_order_summary`
- `workspace.default.gold_sales_by_month`
- `workspace.default.gold_sales_by_category`
- `workspace.default.gold_sales_by_state`
- `workspace.default.gold_seller_performance`
- `workspace.default.gold_delivery_performance`
- `workspace.default.gold_customer_satisfaction`
- `workspace.default.gold_ml_customer_satisfaction`

## Páginas del dashboard

### 1. Executive Overview

Resumen ejecutivo del negocio:

- Total de órdenes
- Clientes únicos
- Revenue total
- Ticket promedio
- Review promedio
- Tasa de atraso
- Tasa de mala review
- Revenue mensual
- Top categorías
- Revenue por estado

### 2. Sales Analysis

Análisis comercial:

- Evolución mensual del revenue
- Categorías con mayor ingreso
- Estados con mayor revenue
- Comportamiento por método de pago
- Valor promedio de orden por método de pago

### 3. Logistics & Sellers

Análisis operacional y de vendedores:

- Top sellers por revenue
- Sellers con mayor tasa de atraso
- Delay promedio por grupo de entrega
- Review promedio según grupo de entrega
- Tabla de detalle de desempeño de vendedores

### 4. Customer Satisfaction & ML

Análisis de satisfacción y preparación para Machine Learning:

- Distribución por grupo de review
- Delay promedio por grupo de review
- Delivery time promedio por grupo de review
- Bad review rate por grupo de entrega
- Distribución de la variable objetivo `target_bad_review`
- Vista previa del dataset ML

## Decisiones de diseño

- Las métricas principales se muestran como tarjetas KPI.
- Las comparaciones entre grupos se visualizan con gráficos de barras.
- Las proporciones se muestran con donut solo cuando representan partes de un total.
- Las tablas se usan para detalle operativo y vista previa del dataset ML.
- Se priorizó una lectura ejecutiva, evitando visualizaciones sobrecargadas.

## Insights iniciales

- El revenue total del dataset supera los 15M.
- La mayoría de las órdenes tienen buena review.
- Existe una diferencia visible entre órdenes atrasadas y órdenes entregadas a tiempo.
- Algunos estados concentran gran parte del revenue.
- Las categorías `health_beauty`, `watches_gifts` y `bed_bath_table` destacan por ingresos.
- El dataset ML presenta desbalance entre buenas y malas reviews, por lo que futuros modelos deberán evaluarse con métricas como precision, recall, F1-score y ROC-AUC.

## Próximo paso

Construir un baseline de Machine Learning usando la tabla:

`workspace.default.gold_ml_customer_satisfaction`