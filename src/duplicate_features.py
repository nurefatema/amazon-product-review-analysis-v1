
from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("AmazonDuplicateReviews") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Read our cleaned reviews
reviews = spark.read.parquet("output/cleaned_reviews")

# Keep only reviews containing usable text
text_reviews = reviews.filter(
    functions.col("has_text") == True
)

# Count identical review texts for each product
duplicate_groups = text_reviews.groupBy(
    "parent_asin",
    "text"
).agg(
    functions.count("*").alias("text_count")
)

# Display repeated review texts
duplicate_groups.filter(
    functions.col("text_count") > 1
).orderBy(
    functions.col("text_count").desc()
).select(
    "parent_asin",
    "text_count",
    "text"
).show(10, truncate=60)


# Keep only text groups appearing more than once
repeated_texts = duplicate_groups.filter(
    functions.col("text_count") > 1
)

# Count reviews belonging to repeated-text groups per product
duplicate_counts = repeated_texts.groupBy(
    "parent_asin"
).agg(
    functions.sum("text_count").alias("duplicate_review_count")
)

# Show products with the most repeated-text reviews
duplicate_counts.orderBy(
    functions.col("duplicate_review_count").desc()
).show(10, truncate=False)

rating_features = spark.read.parquet("output/rating_features")
duplicate_features = rating_features.select(
    "parent_asin",
    "total_reviews"
).join(
    duplicate_counts,
    on="parent_asin",
    how="left"
)
duplicate_features = duplicate_features.fillna({
    "duplicate_review_count": 0
})
duplicate_features = duplicate_features.withColumn(
    "duplicate_ratio",
    functions.col("duplicate_review_count") / functions.col("total_reviews")
)
duplicate_features.orderBy(
    functions.col("duplicate_review_count").desc()
).show(10, truncate=False)
# Save duplicate review features
duplicate_features.write \
    .mode("overwrite") \
    .parquet("output/duplicate_features")

spark.stop()
