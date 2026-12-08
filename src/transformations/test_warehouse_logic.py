import pytest
from pyspark.sql import SparkSession
from src.transformations.cumulative_activity import update_cumulative_user_activity


@pytest.fixture(scope="session")
def spark():
  return (
      SparkSession.builder.master("local[1]")
      .appName("warehouse-unit-tests")
      .getOrCreate()
  )


def test_cumulative_dau_wau_mau(spark):
  yesterday_df = spark.createDataFrame(
      [
          ("u1", ["2026-12-01"]),  # Active 7 days ago -> WAU & MAU, not DAU
          ("u2", ["2026-11-01"]),  # >28 days ago -> pruned, inactive
      ],
      ["user_id", "dates_active"],
  )
  today_events_df = spark.createDataFrame(
      [
          ("u3", "2026-12-08"),  # New active user today -> DAU, WAU, MAU
      ],
      ["user_id", "event_date"],
  )

  result = {
      row["user_id"]: row
      for row in update_cumulative_user_activity(
          yesterday_df, today_events_df, "2026-12-08"
      ).collect()
  }

  assert (result["u1"]["is_dau"], result["u1"]["is_wau"], result["u1"]["is_mau"]) == (0, 1, 1)
  assert (result["u2"]["is_dau"], result["u2"]["is_wau"], result["u2"]["is_mau"]) == (0, 0, 0)
  assert (result["u3"]["is_dau"], result["u3"]["is_wau"], result["u3"]["is_mau"]) == (1, 1, 1)
