
from pyspark.sql import SparkSession

# Create a Spark session
spark = SparkSession.builder \
    .appName("AmazonProductDetection") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true")\
    .getOrCreate()
    
# Load the Amazon reviews
reviews = spark.read.json("data/All_Beauty.jsonl.gz")

# Display the DataFrame schema
reviews.printSchema()

# Display five sample reviews

reviews.select(
    "parent_asin",
    "rating",
    "title",
    "verified_purchase"
).show(5, truncate=25)


# Load product metadata
metadata = spark.read.json("data/meta_All_Beauty.jsonl.gz")

# Display metadata schema
metadata.printSchema()

# Display selected product information
metadata.select(
    "parent_asin",
    "title",
    "main_category",
    "average_rating",
    "rating_number"
).show(5, truncate=25)


spark.stop()
