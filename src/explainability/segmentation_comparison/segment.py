import os
os.environ["CUDA_VISIBLE_DEVICES"] = '6'
import pandas as pd
import subprocess

CSV_FILE = "<PROJECT_DIR>/test_split_0.csv"
OUTPUT_DIR = "segmentation_results"
OUTPUT_TYPE = "npy"
MODEL = "UNet_ResNet50_default"
GPU = "0"  


os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Processing CSV file: {CSV_FILE}")

try:
    df = pd.read_csv(CSV_FILE)
except Exception as e:
    print(f"Error loading CSV file: {e}")
    exit(1)

if 'xray_dcm_path' not in df.columns:
    print("Error: 'xray_dcm_path' column not found in the CSV.")
    exit(1)

df = df[df['xray_dcm_path'].notna() & (df['xray_dcm_path'].str.strip() != "")]
file_paths = df['xray_dcm_path'].tolist()

if not file_paths:
    print("No valid file paths found in CSV. Exiting.")
    exit(1)

print(f"Valid file paths: {file_paths[:5]}")  

for file_path in file_paths:
    print(f"Processing file: {file_path}")
    sp=file_path.split('/')
    mid=sp[-2]+"_"+sp[-3]+"_"+sp[-4]+"_"+sp[-5]
    op_final=OUTPUT_DIR+"/"+mid
    os.makedirs(op_final, exist_ok=True)
    if not os.path.exists(file_path):
        print(f"Error: File or directory does not exist: {file_path}")
        continue
    try:
        result = subprocess.run(
            [
                "cxas_segment",
                "--input", file_path,
                "--output", op_final,
                "--output_type", OUTPUT_TYPE,
                "--gpus", GPU,
                "--model", MODEL,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        print(result.stdout.decode())
    except subprocess.CalledProcessError as e:
        print(f"Error processing file: {file_path}. Continuing with the next file.")
        print(f"Error message: {e.stderr.decode()}")

print(f"Segmentation completed. Results saved in {OUTPUT_DIR}.")
