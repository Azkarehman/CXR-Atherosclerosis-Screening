#!/bin/bash

# Define variables
export CUDA_VISIBLE_DEVICES="5"
CSV_FILE="<PROJECT_DIR>/test_split_0.csv"
OUTPUT_DIR="segmentation_results"
OUTPUT_TYPE="npy"
MODEL="UNet_ResNet50_default"
GPU="0"

mkdir -p "$OUTPUT_DIR"

echo "Processing CSV file: $CSV_FILE"


# Print the header row
header=$(head -n 1 "$CSV_FILE")
# echo "CSV Header: $header"
file_paths=$(awk -F',' '
BEGIN {
    col_index = -1;
}
NR == 1 {
    for (i = 1; i <= NF; i++) {
        if ($i ~ /xray_dcm_path/) {
            col_index = i;
        }
    }
    if (col_index == -1) {
        print "Error: xray_dcm_path column not found in the CSV header." > "/dev/stderr";
        exit 1;
    } else {
        print "Selected column index for xray_dcm_path: " col_index > "/dev/stderr";
    }
}
NR > 1 {
    value = $col_index "";
    if (value != "NA" && value != "" && value ~ /^[^[:space:]]+$/) {
        print value;
    }
}' "$CSV_FILE")




echo "file paths: $file_paths"
if [ -z "$file_paths" ]; then
    echo "No valid file paths found in CSV. Exiting."
    exit 1
fi

# Process each valid file path
while IFS= read -r file_path; do
    echo "Processing file: $file_path"
    
    if [ ! -e "$file_path" ]; then
        echo "Error: File or directory does not exist: $file_path"
        continue
    fi

    cxas_segment \
        --input "$file_path" \
        --output "$OUTPUT_DIR" \
        --output_type "$OUTPUT_TYPE" \
        --gpus "$GPU" \
        --model "$MODEL"
    
    if [ $? -ne 0 ]; then
        echo "Error processing file: $file_path. Continuing with the next file."
    fi
done <<< "$file_paths"

echo "Segmentation completed. Results saved in $OUTPUT_DIR."
