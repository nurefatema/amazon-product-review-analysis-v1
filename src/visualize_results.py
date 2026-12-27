
from pyspark.sql import SparkSession, functions
import matplotlib.pyplot as plt
import os

spark = SparkSession.builder \
    .appName("AmazonVisualizations") \
    .master("local[*]") \
    .getOrCreate()

# Load ranked product results
ranked_products = spark.read.parquet(
    "output/ranked_products"
)

# Retrieve the top 10 products
top_10 = ranked_products.orderBy(
    functions.desc("normalized_score")
).limit(10)

# Convert only these 10 rows to Pandas
top_10_pd = top_10.select(
    "parent_asin",
    "normalized_score"
).toPandas()

# Create output directory
os.makedirs("output/figures", exist_ok=True)

# Create horizontal bar chart
plt.figure(figsize=(10, 6))

plt.barh(
    top_10_pd["parent_asin"],
    top_10_pd["normalized_score"]
)

plt.xlabel("Normalized Suspiciousness Score")
plt.ylabel("Amazon Product ID")
plt.title("Top 10 Products Flagged for Review")

# Put highest-ranked product at the top
plt.gca().invert_yaxis()

plt.tight_layout()

# Save chart

output_path = "output/figures/top_10_suspicious_products.png"

if os.path.exists(output_path):
    os.remove(output_path)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# Calculate weighted contributions to the normalized score
top_10_breakdown = top_10.select(
    "parent_asin",
    (
        20 * functions.col("unverified_ratio_normalized")
    ).alias("unverified_points"),
    (
        30 * functions.col("burst_ratio_normalized")
    ).alias("burst_points"),
    (
        30 * functions.col("duplicate_ratio_normalized")
    ).alias("duplicate_points"),
    (
        20 * functions.col("mismatch_ratio_normalized")
    ).alias("mismatch_points")
).toPandas()

# Create a stacked horizontal bar chart
plt.figure(figsize=(11, 6))

left = [0.0] * len(top_10_breakdown)

for column, label in [
    ("unverified_points", "Unverified"),
    ("burst_points", "Review Burst"),
    ("duplicate_points", "Duplicate Reviews"),
    ("mismatch_points", "Sentiment Mismatch")
]:
    plt.barh(
        top_10_breakdown["parent_asin"],
        top_10_breakdown[column],
        left=left,
        label=label
    )

    left = [
        a + b
        for a, b in zip(left, top_10_breakdown[column])
    ]

plt.xlabel("Contribution to Normalized Suspiciousness Score")
plt.ylabel("Amazon Product ID")
plt.title("Suspiciousness Score Breakdown — Top 10 Products")

plt.gca().invert_yaxis()
plt.legend()
plt.tight_layout()


output_path = "output/figures/suspiciousness_breakdown.png"

if os.path.exists(output_path):
    os.remove(output_path)

plt.savefig(
    output_path,
    dpi=300
)


plt.show()


# Retrieve normalized scores for all eligible products
score_data = ranked_products.select(
    "normalized_score"
).toPandas()

# Create histogram
plt.figure(figsize=(10, 6))

plt.hist(
    score_data["normalized_score"],
    bins=30,
    edgecolor="black"
)

plt.xlabel("Normalized Suspiciousness Score")
plt.ylabel("Number of Products")
plt.title("Distribution of Suspiciousness Scores")

plt.tight_layout()

# Save the histogram

# Save the histogram
output_path = "output/figures/score_distribution.png"

if os.path.exists(output_path):
    os.remove(output_path)

plt.savefig(
    output_path,
    dpi=300
)


plt.show()

spark.stop()
