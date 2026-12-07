#!/bin/bash

# CSV_FILES=("chexagent.csv" "dinov2.csv" "rad_dino.csv" "openclip.csv")
CSV_FILES=("dinov2.csv")
# CSV_FILES=("convnext_large.csv")
# Loop over the CSV file paths
for CSV_PATH in "${CSV_FILES[@]}"; do
  echo "Running with GPU: $GPU and CSV file: $CSV_PATH"
  python save_gradcam_aux.py --csv_path $CSV_PATH
done
