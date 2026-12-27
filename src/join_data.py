
from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("AmazonDataJoin") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

reviews = spark.read.json("data/All_Beauty.jsonl.gz")
metadata = spark.read.json("data/meta_All_Beauty.jsonl.gz")

metadata_selected = metadata.select(
    "parent_asin",
    functions.col("title").alias("product_title"),
    "main_category",
    "average_rating",
    "rating_number"
)

joined = reviews.join(
    metadata_selected,
    on="parent_asin",
    how="inner"
)

print("Total joined rows:", joined.count())

joined.select(
    "parent_asin",
    "product_title",
    "rating",
    "title",
    "verified_purchase"
).show(5, truncate=25)


# Clean review text while preserving reviews
cleaned = joined.withColumn(
    "text",
    functions.coalesce(
        functions.col("text"),
        functions.lit("")
    )
)

# Flag reviews that contain usable text
cleaned = cleaned.withColumn(
    "has_text",
    functions.length(
        functions.trim(functions.col("text"))
    ) > 0
)

# Check the result
cleaned.groupBy("has_text").count().show()

# Set Spark's timezone to UTC
spark.conf.set("spark.sql.session.timeZone", "UTC")

# Convert Unix timestamp (milliseconds) into readable datetime
cleaned = cleaned.withColumn(
    "review_datetime",
    functions.to_timestamp(
        functions.from_unixtime(
            functions.col("timestamp") / 1000
        )
    )
)

# Extract the date from the datetime
cleaned = cleaned.withColumn(
    "review_date",
    functions.to_date(
        functions.col("review_datetime")
    )
)

# Display the converted timestamps
cleaned.select(
    "timestamp",
    "review_datetime",
    "review_date"
).show(5, truncate=False)


cleaned.write \
    .mode("overwrite") \
    .parquet("output/cleaned_reviews")


spark.stop()
