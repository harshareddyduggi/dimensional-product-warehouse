from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def update_cumulative_user_activity(
    yesterday_cumulated_df: DataFrame,
    today_events_df: DataFrame,
    current_date: str,
    lookback_days: int = 28,
) -> DataFrame:
  """Maintains a rolling 28-day date-list array per user to compute DAU, WAU, and MAU

  in a single pass without expensive multi-day self-joins.
  """
  today_active = (
      today_events_df.filter(F.col("event_date") == current_date)
      .select("user_id")
      .distinct()
      .withColumn("is_active_today", F.lit(True))
  )

  joined = yesterday_cumulated_df.alias("y").join(
      today_active.alias("t"), on="user_id", how="full_outer"
  )

  cutoff_date = F.date_sub(F.lit(current_date), lookback_days - 1)

  # Prune dates older than 28 days and prepend current_date if active today
  updated = joined.withColumn(
      "pruned_history",
      F.filter(
          F.coalesce(F.col("y.dates_active"), F.array().cast("array<string>")),
          lambda d: d >= cutoff_date,
      ),
  ).withColumn(
      "dates_active",
      F.when(
          F.col("t.is_active_today") == True,
          F.array_union(F.array(F.lit(current_date)), F.col("pruned_history")),
      ).otherwise(F.col("pruned_history")),
  )

  # Derive DAU, WAU, MAU flags directly from the compact array
  return updated.select(
      F.col("user_id"),
      F.lit(current_date).alias("snapshot_date"),
      F.col("dates_active"),
      F.array_contains(F.col("dates_active"), current_date)
      .cast("int")
      .alias("is_dau"),
      (
          F.size(
              F.filter(
                  F.col("dates_active"),
                  lambda d: d >= F.date_sub(F.lit(current_date), 6),
              )
          )
          > 0
      )
      .cast("int")
      .alias("is_wau"),
      (F.size(F.col("dates_active")) > 0).cast("int").alias("is_mau"),
  )
