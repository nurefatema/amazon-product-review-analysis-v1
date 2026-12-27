
from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("AmazonValidateResults") \
    .master("local[*]") \
    .getOrCreate()

# Load final ranked products
ranked = spark.read.parquet("output/ranked_products")

# Count total rows and unique products
total_rows = ranked.count()
unique_products = ranked.select("parent_asin").distinct().count()

# Count missing scores
missing_scores = ranked.filter(
    functions.col("normalized_score").isNull()
).count()

# Count scores outside the valid range
invalid_scores = ranked.filter(
    (functions.col("normalized_score") < 0) |
    (functions.col("normalized_score") > 100)
).count()

# Verify minimum review threshold
below_threshold = ranked.filter(
    functions.col("total_reviews") < 50
).count()

print("Total ranked products:", total_rows)
print("Unique products:", unique_products)
print("Missing scores:", missing_scores)
print("Invalid scores:", invalid_scores)
print("Products below 50 reviews:", below_threshold)

spark.stop()
