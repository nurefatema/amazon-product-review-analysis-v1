
from pyspark.sql import SparkSession, functions
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF

spark = SparkSession.builder \
    .appName("AmazonTextFeatures") \
    .master("local[*]") \
    .config("spark.sql.caseSensitive", "true") \
    .getOrCreate()

# Read our cleaned Parquet dataset
reviews = spark.read.parquet("output/cleaned_reviews")

# Keep only reviews containing text
text_reviews = reviews.filter(
    functions.col("has_text") == True
)

# Convert review sentences into words
tokenizer = RegexTokenizer(
    inputCol="text",
    outputCol="words",
    pattern=r"\W+",
    toLowercase=True
)

tokenized_reviews = tokenizer.transform(text_reviews)

# Display original text and tokenized words
tokenized_reviews.select(
    "rating",
    "text",
    "words"
).show(5, truncate=60)


# Remove common English stop words
remover = StopWordsRemover(
    inputCol="words",
    outputCol="filtered_words"
)

filtered_reviews = remover.transform(tokenized_reviews)

# Compare original tokens with filtered tokens
filtered_reviews.select(
    "words",
    "filtered_words"
).show(5, truncate=70)


# Convert filtered words into term-frequency vectors
hashing_tf = HashingTF(
    inputCol="filtered_words",
    outputCol="raw_features",
    numFeatures=1000
)

tf_reviews = hashing_tf.transform(filtered_reviews)

tf_reviews.select(
    "filtered_words",
    "raw_features"
).show(5, truncate=60)


# Create the IDF estimator
idf = IDF(
    inputCol="raw_features",
    outputCol="tfidf_features"
)

# Learn IDF weights from the reviews
idf_model = idf.fit(tf_reviews)

# Apply IDF weights to term-frequency vectors
tfidf_reviews = idf_model.transform(tf_reviews)

# Display the TF and TF-IDF vectors
tfidf_reviews.select(
    "raw_features",
    "tfidf_features"
).show(5, truncate=70)


# Define positive and negative words
positive_words = [
    "good", "great", "excellent", "amazing",
    "love", "perfect", "nice", "best"
]

negative_words = [
    "bad", "terrible", "awful", "poor",
    "broken", "disappointed", "worst", "waste"
]

# Count positive and negative words
sentiment_reviews = tokenized_reviews.withColumn(
    "positive_count",
    functions.size(
        functions.array_intersect(
            functions.col("words"),
            functions.array(*[functions.lit(w) for w in positive_words])
        )
    )
).withColumn(
    "negative_count",
    functions.size(
        functions.array_intersect(
            functions.col("words"),
            functions.array(*[functions.lit(w) for w in negative_words])
        )
    )
)

sentiment_reviews.select(
    "rating",
    "text",
    "positive_count",
    "negative_count"
).show(10, truncate=50)


# Calculate sentiment score
sentiment_reviews = sentiment_reviews.withColumn(
    "sentiment_score",
    functions.col("positive_count") - functions.col("negative_count")
)

sentiment_reviews.select(
    "rating",
    "positive_count",
    "negative_count",
    "sentiment_score"
).show(10, truncate=False)


# Detect disagreement between star rating and review sentiment
sentiment_reviews = sentiment_reviews.withColumn(
    "sentiment_mismatch",
    functions.when(
        (
            (functions.col("rating") >= 4) &
            (functions.col("sentiment_score") < 0)
        ) |
        (
            (functions.col("rating") <= 2) &
            (functions.col("sentiment_score") > 0)
        ),
        1
    ).otherwise(0)
)

# Display reviews with sentiment-rating mismatches
sentiment_reviews.filter(
    functions.col("sentiment_mismatch") == 1
).select(
    "rating",
    "text",
    "sentiment_score",
    "sentiment_mismatch"
).show(10, truncate=70)


# Calculate sentiment mismatch statistics for each product
sentiment_features = sentiment_reviews.groupBy("parent_asin").agg(
    functions.count("*").alias("total_text_reviews"),
    functions.sum("sentiment_mismatch").alias("mismatch_count")
)

# Calculate the mismatch ratio
sentiment_features = sentiment_features.withColumn(
    "mismatch_ratio",
    functions.col("mismatch_count") /
    functions.col("total_text_reviews")
)

# Display products with the highest mismatch ratios
sentiment_features.orderBy(
    functions.col("mismatch_ratio").desc()
).show(10, truncate=False)


# Save product-level sentiment features
sentiment_features.write \
    .mode("overwrite") \
    .parquet("output/sentiment_features")



spark.stop()
