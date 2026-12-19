-- 1. Load the 3 raw CSV files into a temporary view
CREATE OR REPLACE VIEW daeh_raw AS
SELECT *
FROM read_csv_auto(
    'C:/Users/verge/OneDrive/Desktop/Proyecto_de_ciencia_de_datos/daeh-prehospital-clustering/data/raw/*.csv',
    all_varchar = true,
    quote = '"',
    escape = '"',
    strict_mode = false
);

-- 2. Feature engineering by zone (DuckDB SQL syntax)
COPY (
    WITH base AS (
        SELECT
            "EVENT ID" AS event_id,
            TRY_CAST("FECHA Y HORA DE LLAMADA CONTESTADA" AS TIMESTAMP) AS call_answered_ts,
            TRY_CAST("FECHA Y HORA CREACIÓN EVENTO" AS TIMESTAMP) AS event_created_ts,
            UPPER(TRIM("MES")) AS month_name,
            TRY_CAST("AÑO" AS INT) AS year,
            UPPER(TRIM("TIPO DE EVENTO")) AS event_type,
            UPPER(TRIM("ZONA")) AS zone,
            UPPER(TRIM("CÓDIGO DE FINALIZACIÓN")) AS completion_code,
            UPPER(TRIM("ESTATUS")) AS status,
            TRY_CAST("PRIORIDAD" AS INT) AS priority,
            TRY_CAST("HORA DEL DIA" AS INT) AS hour_of_day,
            TRY_CAST("DIA" AS INT) AS day_of_month,
            UPPER(TRIM("PSAP")) AS psap,
            CASE
                WHEN regexp_matches("DESDE CREACIÓN HASTA CIERRE", '^[0-9]+:[0-9]{2}:[0-9]{2}$') THEN
                    TRY_CAST(split_part("DESDE CREACIÓN HASTA CIERRE", ':', 1) AS DOUBLE) * 60 +
                    TRY_CAST(split_part("DESDE CREACIÓN HASTA CIERRE", ':', 2) AS DOUBLE) +
                    TRY_CAST(split_part("DESDE CREACIÓN HASTA CIERRE", ':', 3) AS DOUBLE) / 60.0
                ELSE NULL
            END AS duration_min,
            EPOCH(TRY_CAST("FECHA Y HORA CREACIÓN EVENTO" AS TIMESTAMP)) -
            EPOCH(TRY_CAST("FECHA Y HORA DE LLAMADA CONTESTADA" AS TIMESTAMP)) AS creation_latency_sec,
            CASE WHEN "RANGO DE CREACIÓN A DESPACHO DE UNIDAD" LIKE '< 2%' THEN 1 ELSE 0 END AS is_fast_dispatch,
            CASE WHEN "RANGO DE DESPACHO DE UNIDAD A LLEGADA AL EVENTO" LIKE '< 10%' THEN 1 ELSE 0 END AS is_fast_arrival,
            CASE WHEN "CÓDIGO DE FINALIZACIÓN" LIKE '%TRASLADO%' THEN 1 ELSE 0 END AS is_hospital_transfer,
            CASE WHEN "CÓDIGO DE FINALIZACIÓN" LIKE '%NOENCONTR%' THEN 1 ELSE 0 END AS is_event_not_found,
            CASE WHEN TRY_CAST("HORA DEL DIA" AS INT) >= 20 OR TRY_CAST("HORA DEL DIA" AS INT) <= 5 THEN 1 ELSE 0 END AS is_night_event
        FROM daeh_raw
        WHERE "ZONA" IS NOT NULL AND TRIM("ZONA") != ''
    ),
    zone_by_year AS (
        SELECT zone, year, COUNT(*) AS yearly_events
        FROM base
        GROUP BY zone, year
    ),
    zone_volatility AS (
        SELECT
            zone,
            AVG(yearly_events) AS avg_yearly_events,
            STDDEV_SAMP(yearly_events) AS std_yearly_events,
            COALESCE(STDDEV_SAMP(yearly_events) / NULLIF(AVG(yearly_events), 0), 0.0) AS annual_volatility_cv
        FROM zone_by_year
        GROUP BY zone
    ),
    dominant_event_type AS (
        SELECT
            zone,
            event_type,
            COUNT(*) AS event_count,
            ROW_NUMBER() OVER (PARTITION BY zone ORDER BY COUNT(*) DESC) AS rn
        FROM base
        GROUP BY zone, event_type
    )
    SELECT
        b.zone,
        ANY_VALUE(b.psap) AS psap,
        COUNT(*) AS total_events,
        ROUND(AVG(b.duration_min), 2) AS avg_duration_min,
        ROUND(QUANTILE_CONT(b.duration_min, 0.5), 2) AS median_duration_min,
        ROUND(QUANTILE_CONT(b.duration_min, 0.90), 2) AS p90_duration_min,
        ROUND(AVG(CASE WHEN b.creation_latency_sec BETWEEN 0 AND 3600 THEN b.creation_latency_sec END), 2) AS avg_creation_latency_sec,
        ROUND(AVG(CASE WHEN b.priority = 1 THEN 1.0 ELSE 0.0 END), 4) AS pct_priority_1,
        ROUND(AVG(b.is_fast_dispatch), 4) AS pct_fast_dispatch,
        ROUND(AVG(b.is_fast_arrival), 4) AS pct_fast_arrival,
        ROUND(AVG(b.is_hospital_transfer), 4) AS pct_hospital_transfer,
        ROUND(AVG(b.is_event_not_found), 4) AS pct_event_not_found,
        ROUND(AVG(b.is_night_event), 4) AS pct_night_event,
        ROUND(v.annual_volatility_cv, 4) AS annual_volatility_cv,
        MAX(dt.event_type) AS dominant_event_type
    FROM base b
    LEFT JOIN zone_volatility v ON b.zone = v.zone
    LEFT JOIN dominant_event_type dt ON b.zone = dt.zone AND dt.rn = 1
    GROUP BY b.zone, v.annual_volatility_cv
    HAVING COUNT(*) >= 50
    ORDER BY total_events DESC
) TO 'C:/Users/verge/OneDrive/Desktop/Proyecto_de_ciencia_de_datos/daeh-prehospital-clustering/data/gold/zone_features.parquet' (FORMAT PARQUET);