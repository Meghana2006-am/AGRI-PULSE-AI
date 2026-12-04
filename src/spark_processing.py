"""Module B: Big Data processing using Apache Spark (PySpark) in local mode."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import pandas as pd

from src.config import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    FEATURE_SPECS,
    SPARK_OUTPUT_PATH,
    TARGET_COLUMN,
)

LOCAL_VS_CLUSTER_EXPLANATION = """
**Local Spark Execution vs. Distributed Multi-Node Cluster**

- **Current Mode (`local[2]`):** AGRI-PULSE AI runs Apache Spark inside a **single local JVM** on this Windows laptop using 2 worker threads and `1g` driver memory (`spark.sql.shuffle.partitions=4`). There is **no multi-node cluster**, no external YARN/Kubernetes manager, and no HDFS cluster running.
- **Distributed Cluster Mode:** In production big-data deployments (e.g., Spark on YARN, Kubernetes, or Standalone clusters), a Spark Driver coordinates multiple Executor JVMs across separate physical/virtual worker machines reading distributed storage (HDFS, S3, ADLS).
- **Why Local Mode Still Matters:** The exact same PySpark DataFrame API transformations (`spark.read.csv`, `.filter()`, `.groupBy()`, `.agg()`, `.summary()`) and Catalyst optimizer execution plans are used here, making the processing code structurally cluster-ready while remaining lightweight enough for an 8 GB RAM laptop.
""".strip()


def _detect_compatible_java_home() -> tuple[str | None, str]:
    """Ensure JAVA_HOME points to JDK 17 or JDK 21 when available on Windows.

    PySpark can fail on Java 24+ due to SecurityManager / Subject restrictions.
    """
    current_java_home = os.environ.get("JAVA_HOME", "").strip()
    if current_java_home:
        lower_home = current_java_home.lower()
        if any(tag in lower_home for tag in ("jdk-17", "jdk-21", "jdk17", "jdk21")) and Path(current_java_home).exists():
            return current_java_home, f"Using existing JAVA_HOME ({current_java_home})."

    search_roots = [
        Path("C:/Program Files/Eclipse Adoptium"),
        Path("C:/Program Files/Java"),
        Path("C:/Program Files/Microsoft"),
        Path("C:/Program Files/Amazon Corretto"),
    ]
    preferred_prefixes = ("jdk-21", "jdk-17")

    for prefix in preferred_prefixes:
        for root in search_roots:
            if not root.exists():
                continue
            matches = sorted(root.glob(f"{prefix}*"), reverse=True)
            for candidate in matches:
                java_exe = candidate / "bin" / "java.exe"
                if java_exe.exists():
                    os.environ["JAVA_HOME"] = str(candidate)
                    bin_dir = str(candidate / "bin")
                    current_path = os.environ.get("PATH", "")
                    if bin_dir.lower() not in current_path.lower():
                        os.environ["PATH"] = f"{bin_dir};{current_path}"
                    return str(candidate), (
                        f"Configured process JAVA_HOME to compatible JDK at '{candidate}' "
                        f"(overriding '{current_java_home or 'unset'}')."
                    )

    if current_java_home:
        return current_java_home, f"Using system JAVA_HOME ({current_java_home})."
    return None, "JAVA_HOME is not explicitly set; relying on system PATH java."


def configure_spark_environment() -> dict[str, str | None]:
    """Configure Windows-friendly environment variables for local PySpark execution."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    java_home, java_note = _detect_compatible_java_home()
    return {
        "python_executable": sys.executable,
        "java_home": java_home,
        "java_note": java_note,
        "spark_local_ip": os.environ.get("SPARK_LOCAL_IP"),
    }


def create_spark_session(app_name: str = "AGRI-PULSE-AI") -> tuple[Any, dict[str, str | None]]:
    """Create or retrieve a lightweight local PySpark SparkSession suitable for 8 GB RAM."""
    env_info = configure_spark_environment()

    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:
        raise ImportError(
            "PySpark is not installed. Run 'pip install pyspark' inside your Python environment."
        ) from exc

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[2]")
        .config("spark.driver.memory", "1g")
        .config("spark.executor.memory", "1g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark, env_info


def _format_schema_tree(schema: Any) -> str:
    """Format a PySpark StructType schema into a readable tree string."""
    lines = ["root"]
    for field in schema.fields:
        lines.append(
            f" |-- {field.name}: {field.dataType.simpleString()} (nullable = {str(field.nullable).lower()})"
        )
    return "\n".join(lines)


def run_spark_analysis(
    source: str | Path | pd.DataFrame | None = None,
    filters: dict[str, Any] | None = None,
    save_summary_csv: bool = True,
    spark_session: Any | None = None,
) -> dict[str, Any]:
    """Execute genuine PySpark DataFrame ingestion, cleaning, filtering, and aggregations.

    Args:
        source: CSV file path or Pandas DataFrame (written to a temporary CSV so Spark
            performs genuine CSV parsing). Defaults to ``DEFAULT_DATASET_PATH``.
        filters: Optional dict supporting ``crops``, ``min_temp``, ``max_temp``,
            ``min_rainfall``, ``max_rainfall``, ``min_ph``, ``max_ph``.
        save_summary_csv: Whether to save the Spark crop aggregation summary CSV.
        spark_session: Optional pre-existing SparkSession.

    Returns:
        Dictionary containing Spark metadata, schema, sample rows, cleaning counts,
        crop-wise aggregations, soil pH summary, and statistical summaries.
    """
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType

    start_time = time.perf_counter()

    if spark_session is None:
        spark, env_info = create_spark_session()
    else:
        spark = spark_session
        env_info = configure_spark_environment()

    temp_csv_path: Path | None = None
    try:
        if source is None:
            csv_path = DEFAULT_DATASET_PATH
        elif isinstance(source, pd.DataFrame):
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8")
            temp_csv_path = Path(tmp.name)
            tmp.close()
            source.to_csv(temp_csv_path, index=False)
            csv_path = temp_csv_path
        else:
            csv_path = Path(source)

        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset CSV not found at '{csv_path}'.")

        # 1. Load agricultural CSV into a Spark DataFrame
        raw_df = spark.read.csv(str(csv_path), header=True, inferSchema=True)
        for col_name in raw_df.columns:
            stripped = col_name.strip()
            if stripped != col_name:
                raw_df = raw_df.withColumnRenamed(col_name, stripped)

        initial_count = int(raw_df.count())

        # Capture Spark schema metadata & sample records
        schema_info = [
            {
                "Column": field.name,
                "Spark Data Type": field.dataType.simpleString(),
                "Nullable": field.nullable,
            }
            for field in raw_df.schema.fields
        ]
        schema_tree = _format_schema_tree(raw_df.schema)
        sample_records = raw_df.limit(10).toPandas()

        # 2. Perform PySpark data cleaning & type casting
        clean_df = raw_df.withColumn(TARGET_COLUMN, F.trim(F.lower(F.col(TARGET_COLUMN))))
        for feat in FEATURE_COLUMNS:
            clean_df = clean_df.withColumn(feat, F.col(feat).cast(DoubleType()))

        # Compute null counts across columns inside Spark
        null_exprs = [
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
            for c in FEATURE_COLUMNS + [TARGET_COLUMN]
        ]
        null_row = clean_df.agg(*null_exprs).collect()[0].asDict()
        spark_null_counts = {k: int(v or 0) for k, v in null_row.items()}

        # Drop missing values and invalid labels
        clean_df = clean_df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
        clean_df = clean_df.filter(F.col(TARGET_COLUMN) != "")

        # Enforce configured agronomic bounds via Spark filter
        for feat in FEATURE_COLUMNS:
            spec = FEATURE_SPECS[feat]
            clean_df = clean_df.filter(
                (F.col(feat) >= float(spec["min"])) & (F.col(feat) <= float(spec["max"]))
            )

        clean_df = clean_df.dropDuplicates()
        clean_df.cache()
        cleaned_count = int(clean_df.count())

        # 3. Apply optional agricultural filters in Spark
        filtered_df = clean_df
        if filters:
            crops = filters.get("crops")
            if crops:
                normalized_crops = [str(c).strip().lower() for c in crops]
                filtered_df = filtered_df.filter(F.col(TARGET_COLUMN).isin(normalized_crops))
            if filters.get("min_temp") is not None:
                filtered_df = filtered_df.filter(F.col("temperature") >= float(filters["min_temp"]))
            if filters.get("max_temp") is not None:
                filtered_df = filtered_df.filter(F.col("temperature") <= float(filters["max_temp"]))
            if filters.get("min_rainfall") is not None:
                filtered_df = filtered_df.filter(F.col("rainfall") >= float(filters["min_rainfall"]))
            if filters.get("max_rainfall") is not None:
                filtered_df = filtered_df.filter(F.col("rainfall") <= float(filters["max_rainfall"]))
            if filters.get("min_ph") is not None:
                filtered_df = filtered_df.filter(F.col("ph") >= float(filters["min_ph"]))
            if filters.get("max_ph") is not None:
                filtered_df = filtered_df.filter(F.col("ph") <= float(filters["max_ph"]))

        filtered_count = int(filtered_df.count())

        # 4. Group by crop category and compute agricultural averages & dispersion
        crop_agg_df = (
            filtered_df.groupBy(TARGET_COLUMN)
            .agg(
                F.count("*").alias("record_count"),
                F.round(F.avg("N"), 2).alias("avg_N"),
                F.round(F.avg("P"), 2).alias("avg_P"),
                F.round(F.avg("K"), 2).alias("avg_K"),
                F.round(F.avg("temperature"), 2).alias("avg_temperature"),
                F.round(F.avg("humidity"), 2).alias("avg_humidity"),
                F.round(F.avg("ph"), 2).alias("avg_ph"),
                F.round(F.avg("rainfall"), 2).alias("avg_rainfall"),
                F.round(F.min("rainfall"), 2).alias("min_rainfall"),
                F.round(F.max("rainfall"), 2).alias("max_rainfall"),
                F.round(F.stddev("N"), 2).alias("std_N"),
            )
            .orderBy(F.col("record_count").desc(), F.col(TARGET_COLUMN).asc())
        )
        crop_aggregations_pd = crop_agg_df.toPandas()

        # 5. Soil pH categorization using Spark conditional expressions
        soil_ph_df = (
            filtered_df.withColumn(
                "soil_ph_category",
                F.when(F.col("ph") < 6.5, "Acidic (< 6.5)")
                .when(F.col("ph") <= 7.5, "Neutral (6.5 - 7.5)")
                .otherwise("Alkaline (> 7.5)"),
            )
            .groupBy("soil_ph_category")
            .agg(
                F.count("*").alias("record_count"),
                F.round(F.avg("N"), 2).alias("avg_N"),
                F.round(F.avg("P"), 2).alias("avg_P"),
                F.round(F.avg("K"), 2).alias("avg_K"),
                F.round(F.avg("rainfall"), 2).alias("avg_rainfall"),
            )
            .orderBy(F.col("record_count").desc())
        )
        soil_ph_pd = soil_ph_df.toPandas()

        # 6. Statistical summary via Spark .summary()
        spark_summary_pd = (
            filtered_df.select(FEATURE_COLUMNS)
            .summary("count", "mean", "stddev", "min", "50%", "max")
            .toPandas()
        )

        # Save analytical summary CSV via Pandas (avoids requiring winutils.exe on Windows)
        if save_summary_csv and not crop_aggregations_pd.empty:
            SPARK_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            crop_aggregations_pd.to_csv(SPARK_OUTPUT_PATH, index=False)

        cleaned_pd = clean_df.toPandas()
        clean_df.unpersist()

        elapsed = round(time.perf_counter() - start_time, 3)

        return {
            "status": "success",
            "spark_version": spark.version,
            "app_name": spark.sparkContext.appName,
            "master": spark.sparkContext.master,
            "execution_mode": "Local Single-JVM Execution (Not a Distributed Cluster)",
            "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
            "driver_memory": spark.conf.get("spark.driver.memory"),
            "env_info": env_info,
            "initial_count": initial_count,
            "cleaned_count": cleaned_count,
            "filtered_count": filtered_count,
            "removed_during_cleaning": initial_count - cleaned_count,
            "num_partitions": raw_df.rdd.getNumPartitions(),
            "spark_null_counts": spark_null_counts,
            "schema_info": schema_info,
            "schema_tree": schema_tree,
            "sample_records": sample_records,
            "crop_aggregations": crop_aggregations_pd,
            "soil_ph_distribution": soil_ph_pd,
            "spark_summary": spark_summary_pd,
            "cleaned_dataframe": cleaned_pd,
            "processing_time_sec": elapsed,
            "summary_csv_path": str(SPARK_OUTPUT_PATH) if save_summary_csv else None,
        }
    finally:
        if temp_csv_path is not None and temp_csv_path.exists():
            try:
                temp_csv_path.unlink()
            except OSError:
                pass
