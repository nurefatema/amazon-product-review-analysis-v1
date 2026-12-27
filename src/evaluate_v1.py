from pyspark.sql import SparkSession, functions
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder \
    .appName("EvaluateV1") \
    .master("local[*]") \
    .getOrCreate()

# Read manual labels
manual = spark.read.csv(
    "manual_labels.csv",
    header=True,
    inferSchema=True
)
manual = manual.withColumnRenamed("Manual label", "manual_label")
manual = manual.withColumnRenamed("Total reviews", "total_reviews")
manual = manual.withColumnRenamed("Confidence", "confidence")
manual = manual.withColumnRenamed("Reason", "reason")

# Read V1 results
v1 = spark.read.parquet("output/ranked_products")

# Select required columns
v1 = v1.select("parent_asin", "normalized_score")

# Join manual labels with V1 results
comparison = manual.join(v1, "parent_asin", "inner")

# Display comparison
comparison.select(
    "parent_asin",
    "manual_label",
    "normalized_score"
).orderBy(
    functions.desc("normalized_score")
).show(50, truncate=False)

# Check matched products
print("Matched products:", comparison.count())

# Average V1 score for each manual label
comparison.groupBy("manual_label").agg(
    functions.count("*").alias("total_products"),
    functions.avg("normalized_score").alias("avg_v1_score")
).show()

# Exclude uncertain manual labels
evaluation_data = comparison.filter(
    functions.col("manual_label") != -1
)

print("Evaluation products:", evaluation_data.count())

evaluator = BinaryClassificationEvaluator(
    labelCol="manual_label",
    rawPredictionCol="normalized_score",
    metricName="areaUnderROC"
)

auc = evaluator.evaluate(evaluation_data)

print("V1 ROC-AUC:", auc)
spark.stop()