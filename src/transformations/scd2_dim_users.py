from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def upsert_dim_users_scd2(
    spark: SparkSession,
    updates_df: DataFrame,
    target_table_path: str,
    run_date: str,
) -> None:
  """Performs idempotent SCD Type 2 MERGE on dim_users using Delta Lake.

  Tracks historical changes to user_tier, country, and device_os.
  """
  # Hash tracked attributes to detect genuine state changes cleanly
  staged_updates = updates_df.withColumn(
      "attr_hash",
      F.sha2(F.concat_ws("||", "user_tier", "country", "device_os"), 256),
  )

  if not DeltaTable.isDeltaTable(spark, target_table_path):
    initial_df = (
        staged_updates.withColumn("effective_start_date", F.lit(run_date))
        .withColumn("effective_end_date", F.lit("9999-12-31"))
        .withColumn("is_current", F.lit(True))
    )
    initial_df.write.format("delta").save(target_table_path)
    return

  target_delta = DeltaTable.forPath(spark, target_table_path)
  target_df = target_delta.toDF().filter(F.col("is_current") == True)

  # Identify records where tracked attributes changed
  changed_records = (
      staged_updates.alias("src")
      .join(target_df.alias("tgt"), on="user_id", how="inner")
      .filter(F.col("src.attr_hash") != F.col("tgt.attr_hash"))
      .select("src.*")
  )

  # Stage rows to both expire old records (mergeKey = user_id)
  # and insert new active versions (mergeKey = NULL)
  expire_rows = staged_updates.withColumn("merge_key", F.col("user_id"))
  insert_new_versions = changed_records.withColumn(
      "merge_key", F.lit(None).cast("string")
  )
  merged_stage = expire_rows.unionByName(insert_new_versions)

  (
      target_delta.alias("tgt")
      .merge(
          merged_stage.alias("src"),
          "tgt.user_id = src.merge_key AND tgt.is_current = true",
      )
      .whenMatchedUpdate(
          condition="tgt.attr_hash <> src.attr_hash",
          set={
              "effective_end_date": F.lit(run_date),
              "is_current": F.lit(False),
          },
      )
      .whenNotMatchedInsert(
          values={
              "user_id": "src.user_id",
              "user_tier": "src.user_tier",
              "country": "src.country",
              "device_os": "src.device_os",
              "attr_hash": "src.attr_hash",
              "effective_start_date": F.lit(run_date),
              "effective_end_date": F.lit("9999-12-31"),
              "is_current": F.lit(True),
          }
      )
      .execute()
  )
