
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("ReadCleanedReviews") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Read our cleaned dataset
cleaned = spark.read.parquet("output/cleaned_reviews")

# Verify the number of reviews
print("Total reviews:", cleaned.count())

# Display selected columns
cleaned.select(
    "parent_asin",
    "rating",
    "verified_purchase",
    "has_text",
    "review_date"
).show(5, truncate=False)

spark.stop()
