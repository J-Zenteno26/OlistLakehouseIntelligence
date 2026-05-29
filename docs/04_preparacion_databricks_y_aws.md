# 04 - Preparación para Databricks y AWS

## Proyecto

**Olist Lakehouse Intelligence**

Este documento define la transición del proyecto desde un flujo local con pandas y Parquet hacia una arquitectura Lakehouse usando Databricks, Delta Lake y AWS.

---

## Estado actual del proyecto

Actualmente el proyecto ya cuenta con una arquitectura local por capas:

```text
data/raw/olist      → CSV originales
data/bronze/olist   → Parquet crudo con metadata de ingesta
data/silver/olist   → Parquet limpio, tipado y normalizado
data/gold/olist     → Parquet analítico para negocio y ML