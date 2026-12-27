
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("AmazonCombineFeatures") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Load the four saved feature datasets
rating_features = spark.read.parquet("output/rating_features")
burst_features = spark.read.parquet("output/burst_features")
duplicate_features = spark.read.parquet("output/duplicate_features")
sentiment_features = spark.read.parquet("output/sentiment_features")

# Inspect the schemas before joining
#print("RATING FEATURES:")
#rating_features.printSchema()

#print("BURST FEATURES:")
#burst_features.printSchema()

#print("DUPLICATE FEATURES:")
#duplicate_features.printSchema()

#print("SENTIMENT FEATURES:")
#sentiment_features.printSchema()


# Select only the necessary burst columns
burst_selected = burst_features.select(
    "parent_asin",
    "max_daily_reviews",
    "burst_ratio"
)

# Join rating features with burst features
combined_features = rating_features.join(
    burst_selected,
    on="parent_asin",
    how="left"
)

# Inspect the result
#combined_features.printSchema()
#combined_features.show(5, truncate=False)


# Select the necessary duplicate features
duplicate_selected = duplicate_features.select(
    "parent_asin",
    "duplicate_review_count",
    "duplicate_ratio"
)

# Join duplicate features with the combined DataFrame
combined_features = combined_features.join(
    duplicate_selected,
    on="parent_asin",
    how="left"
)

# Display the updated schema and sample results
#combined_features.printSchema()

combined_features.select(
    "parent_asin",
    "total_reviews",
    "burst_ratio",
    "duplicate_review_count",
    "duplicate_ratio"
).show(10, truncate=False)


# Select sentiment-related columns
sentiment_selected = sentiment_features.select(
    "parent_asin",
    "total_text_reviews",
    "mismatch_count",
    "mismatch_ratio"
)

# Join sentiment features
combined_features = combined_features.join(
    sentiment_selected,
    on="parent_asin",
    how="left"
)

# Display the updated schema
combined_features.printSchema()

# Display selected features
combined_features.select(
    "parent_asin",
    "total_reviews",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_count",
    "mismatch_ratio"
).show(10, truncate=False)



from pyspark.sql import functions

# Count total product rows
total_products = combined_features.count()

# Count unique products
unique_products = combined_features.select(
    "parent_asin"
).distinct().count()

# Check missing values in important feature columns
combined_features.select(
    *[
        functions.sum(
            functions.col(c).isNull().cast("int")
        ).alias(c)
        for c in [
            "burst_ratio",
            "duplicate_ratio",
            "mismatch_ratio"
        ]
    ]
).show()

print("Total product rows:", total_products)
print("Unique products:", unique_products)


from pyspark.sql import functions

# Mark products without sentiment information
combined_features = combined_features.withColumn(
    "sentiment_missing",
    functions.col("mismatch_ratio").isNull()
)

# Replace missing sentiment values for scoring
combined_features = combined_features.fillna({
    "total_text_reviews": 0,
    "mismatch_count": 0,
    "mismatch_ratio": 0.0
})

# Verify missing values have been handled
combined_features.select(
    functions.sum(
        functions.col("mismatch_ratio").isNull().cast("int")
    ).alias("missing_mismatch_ratio"),
    functions.sum(
        functions.col("sentiment_missing").cast("int")
    ).alias("products_without_sentiment")
).show()

combined_features.write.mode("overwrite").parquet(
    "output/combined_features"
)
spark.stop()
