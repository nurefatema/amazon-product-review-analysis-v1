from pyspark.sql import SparkSession, functions

spark = SparkSession.builder \
    .appName("SelectManualProducts") \
    .master("local[*]") \
    .getOrCreate()

# Load the original cleaned reviews
reviews = spark.read.parquet("output/cleaned_reviews")

# Count reviews for each product
products = reviews.groupBy("parent_asin").agg(
    functions.count("*").alias("total_reviews")
)

# Select eligible products
eligible_products = products.filter(
    functions.col("total_reviews") >= 50
)

# Randomly select 50 products
selected_products = eligible_products.orderBy(
    functions.rand(seed=42),
    "parent_asin"
).limit(50)

selected_products.show(50, truncate=False)

spark.stop()