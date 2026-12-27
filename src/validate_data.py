
from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("AmazonDataValidation") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Load reviews
reviews = spark.read.json("data/All_Beauty.jsonl.gz")

# Load metadata
metadata = spark.read.json("data/meta_All_Beauty.jsonl.gz")

# Count total records
print("Total reviews:", reviews.count())
print("Total metadata records:", metadata.count())

# Count missing product identifiers
print("Reviews with missing ASIN:",
      reviews.filter(
          functions.col("parent_asin").isNull()
      ).count())

print("Metadata with missing ASIN:",
      metadata.filter(
          functions.col("parent_asin").isNull()
      ).count())

# Check duplicate product identifiers in metadata
duplicates = metadata.groupBy("parent_asin") \
    .count() \
    .filter(functions.col("count") > 1)

print("Number of duplicated product identifiers:",
      duplicates.count())

# Find reviews whose product identifier is absent from metadata
unmatched_reviews = reviews.join(
    metadata.select("parent_asin"),
    on="parent_asin",
    how="left_anti"
)

print("Reviews without matching metadata:",
      unmatched_reviews.count())


# Validate review content
invalid_reviews = reviews.agg(
    functions.sum(
        functions.when(
            functions.col("rating").isNull() |
            (~functions.col("rating").between(1, 5)),
            1
        ).otherwise(0)
    ).alias("invalid_ratings"),

    functions.sum(
        functions.when(
            functions.col("text").isNull() |
            (functions.trim(functions.col("text")) == ""),
            1
        ).otherwise(0)
    ).alias("missing_or_empty_text"),

    functions.sum(
        functions.when(
            functions.col("timestamp").isNull(),
            1
        ).otherwise(0)
    ).alias("missing_timestamps"),

    functions.sum(
        functions.when(
            functions.col("verified_purchase").isNull(),
            1
        ).otherwise(0)
    ).alias("missing_verified_purchase")
)

invalid_reviews.show()


spark.stop()
