
from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("AmazonSuspiciousScore") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Load combined product features
features = spark.read.parquet("output/combined_features")

# Inspect available columns and product counts
features.printSchema()

print("Total products:", features.count())

# Examine review-count distribution
features.select(
    "parent_asin",
    "total_reviews",
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio"
).orderBy(
    functions.desc("total_reviews")
).show(10, truncate=False)


# Keep products with at least 20 reviews
eligible_products = features.filter(
    functions.col("total_reviews") >= 20
)

# Count eligible products
print("Total products:", features.count())
print("Eligible products:", eligible_products.count())

# Inspect the eligible products
eligible_products.select(
    "parent_asin",
    "total_reviews",
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio"
).orderBy(
    functions.desc("total_reviews")
).show(10, truncate=False)


# Calculate the weighted suspiciousness score
scored_products = eligible_products.withColumn(
    "suspicious_score",
    100 * (
        0.20 * functions.col("unverified_ratio") +
        0.30 * functions.col("burst_ratio") +
        0.30 * functions.col("duplicate_ratio") +
        0.20 * functions.col("mismatch_ratio")
    )
)

# Rank products by suspiciousness score
ranked_products = scored_products.orderBy(
    functions.desc("suspicious_score")
)

# Display the top 10 ranked products
ranked_products.select(
    "parent_asin",
    "total_reviews",
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio",
    "suspicious_score"
).show(10, truncate=False)


# Calculate the contribution of each feature
score_breakdown = ranked_products.select(
    "parent_asin",
    "total_reviews",
    (100 * 0.20 * functions.col("unverified_ratio")).alias("unverified_points"),
    (100 * 0.30 * functions.col("burst_ratio")).alias("burst_points"),
    (100 * 0.30 * functions.col("duplicate_ratio")).alias("duplicate_points"),
    (100 * 0.20 * functions.col("mismatch_ratio")).alias("mismatch_points"),
    "suspicious_score"
)

# Display the score breakdown for the top 10 products
score_breakdown.show(10, truncate=False)


# Compare results using a minimum of 50 reviews
eligible_50 = scored_products.filter(
    functions.col("total_reviews") >= 50
)

print("Products with at least 20 reviews:", scored_products.count())
print("Products with at least 50 reviews:", eligible_50.count())

# Show top 10 products with at least 50 reviews
eligible_50.select(
    "parent_asin",
    "total_reviews",
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio",
    "suspicious_score"
).orderBy(
    functions.desc("suspicious_score")
).show(10, truncate=False)



# Examine the distribution of suspiciousness features
eligible_50.select(
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio"
).summary(
    "mean",
    "stddev",
    "min",
    "25%",
    "50%",
    "75%",
    "max"
).show(truncate=False)


# Features to normalize
feature_columns = [
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio"
]

# Calculate minimum and maximum for each feature
stats = eligible_50.agg(
    *[
        functions.min(c).alias(c + "_min")
        for c in feature_columns
    ],
    *[
        functions.max(c).alias(c + "_max")
        for c in feature_columns
    ]
).first()

# Normalize each feature
normalized_products = eligible_50

for c in feature_columns:
    min_value = stats[c + "_min"]
    max_value = stats[c + "_max"]

    if max_value > min_value:
        normalized_products = normalized_products.withColumn(
            c + "_normalized",
            (functions.col(c) - min_value) /
            (max_value - min_value)
        )
    else:
        normalized_products = normalized_products.withColumn(
            c + "_normalized",
            functions.lit(0.0)
        )

# Display normalized values
normalized_products.select(
    "parent_asin",
    "total_reviews",
    "unverified_ratio_normalized",
    "burst_ratio_normalized",
    "duplicate_ratio_normalized",
    "mismatch_ratio_normalized"
).show(10, truncate=False)


# Calculate suspiciousness score using normalized features
normalized_scored = normalized_products.withColumn(
    "normalized_score",
    100 * (
        0.20 * functions.col("unverified_ratio_normalized") +
        0.30 * functions.col("burst_ratio_normalized") +
        0.30 * functions.col("duplicate_ratio_normalized") +
        0.20 * functions.col("mismatch_ratio_normalized")
    )
)

# Rank products using the normalized score
normalized_ranked = normalized_scored.orderBy(
    functions.desc("normalized_score")
)

# Display the top 10 products
normalized_ranked.select(
    "parent_asin",
    "total_reviews",
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio",
    "suspicious_score",
    "normalized_score"
).show(10, truncate=False)


# Save the ranked products with both scoring methods
final_ranked = normalized_ranked.select(
    "parent_asin",
    "total_reviews",
    "avg_rating",
    "unverified_ratio",
    "burst_ratio",
    "duplicate_ratio",
    "mismatch_ratio",
    "sentiment_missing",
    "suspicious_score",
    "normalized_score",
    "unverified_ratio_normalized",
    "burst_ratio_normalized",
    "duplicate_ratio_normalized",
    "mismatch_ratio_normalized",
)

final_ranked.write.mode("overwrite").parquet(
    "output/ranked_products"
)

print("Ranked products saved successfully.")
print("Total ranked products:", final_ranked.count())




spark.stop()
