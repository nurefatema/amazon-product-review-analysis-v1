
#!/bin/bash
set -e

echo "Starting Amazon Suspicious Product Detection V1..."

python src/join_data.py
python src/rating_features.py
python src/burst_features.py
python src/duplicate_features.py
python src/text_features.py
python src/combine_features.py
python src/suspicious_score.py
python src/visualize_results.py
python src/validate_results.py

echo "V1 pipeline completed successfully!"
