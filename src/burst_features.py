
from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("AmazonReviewBursts") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Read the cleaned Parquet dataset
reviews = spark.read.parquet("output/cleaned_reviews")

# Count reviews for each product on each date
daily_reviews = reviews.groupBy(
    "parent_asin",
    "review_date"
).agg(
    functions.count("*").alias("daily_review_count")
)

# Show the 10 highest daily review counts
daily_reviews.orderBy(
    functions.col("daily_review_count").desc()
).show(10, truncate=False)

max_daily_reviews = daily_reviews.groupBy(
    "parent_asin"
).agg(
    functions.max("daily_review_count").alias("max_daily_reviews")
)

max_daily_reviews.orderBy(
    functions.col("max_daily_reviews").desc()
).show(10, truncate=False)

rating_features = spark.read.parquet("output/rating_features")
burst_features = max_daily_reviews.join(
    rating_features.select("parent_asin", "total_reviews"),
    on="parent_asin",
    how="inner"
)
burst_features = burst_features.withColumn(
    "burst_ratio",
    functions.col("max_daily_reviews") / functions.col("total_reviews")
)
burst_features.orderBy(
    functions.col("max_daily_reviews").desc()
).show(10, truncate=False)

# Save product-level review burst features
burst_features.write \
    .mode("overwrite") \
    .parquet("output/burst_features")

spark.stop()
