
from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("AmazonRatingFeatures") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Read the cleaned Parquet dataset
reviews = spark.read.parquet("output/cleaned_reviews")

# Calculate rating statistics for each product
rating_features = reviews.groupBy("parent_asin").agg(
    functions.count("*").alias("total_reviews"),
    functions.avg("rating").alias("avg_rating"),
    functions.sum(
        functions.when(functions.col("rating") == 1, 1).otherwise(0)
    ).alias("one_star_count"),
    functions.sum(
        functions.when(functions.col("rating") == 5, 1).otherwise(0)
    ).alias("five_star_count"),
    functions.sum(
        functions.when(functions.col("verified_purchase") == False, 1).otherwise(0)
    ).alias("unverified_count"),
    
)

##rating_features.show(10, truncate=False)

rating_features = rating_features.withColumn(
    "one_star_ratio",
    functions.col("one_star_count") / functions.col("total_reviews")
)

rating_features = rating_features.withColumn(
    "five_star_ratio",
    functions.col("five_star_count") / functions.col("total_reviews")
)

rating_features.show(10, truncate=False)

rating_features = rating_features.withColumn(
    "unverified_ratio",
    functions.col("unverified_count") / functions.col("total_reviews")
)
rating_features.select(
    "parent_asin",
    "total_reviews",
    "unverified_count",
    "unverified_ratio"
).show(10, truncate=False)


# Save product-level rating features
rating_features.write \
    .mode("overwrite") \
    .parquet("output/rating_features")


spark.stop()
