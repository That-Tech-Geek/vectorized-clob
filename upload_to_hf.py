import os
import argparse
import pyarrow.parquet as pq
import pyarrow as pa
from huggingface_hub import HfApi

def compress_and_upload(input_path, repo_name):
    # Locate parquet files in directory
    parquet_files = []
    if os.path.isdir(input_path):
        for f in os.listdir(input_path):
            if f.endswith(".parquet"):
                parquet_files.append(os.path.join(input_path, f))
    elif os.path.isfile(input_path) and input_path.endswith(".parquet"):
        parquet_files.append(input_path)

    if not parquet_files:
        print("[!] No parquet files found to compress and upload.")
        return

    print(f"[*] Found {len(parquet_files)} parquet file(s) for compression...")

    # Compressed file path
    output_dir = os.path.dirname(parquet_files[0])
    compressed_file_path = os.path.join(output_dir, "sim_ticks_compressed.parquet")

    # Read table and re-write using Zstandard compression level 3
    for fp in parquet_files:
        print(f"[*] Reading {fp}...")
        table = pq.read_table(fp)
        
        print(f"[*] Compressing table into ZSTD format (level 3) -> {compressed_file_path}")
        pq.write_table(
            table,
            compressed_file_path,
            compression="zstd",
            compression_level=3
        )
        
        orig_size = os.path.getsize(fp)
        comp_size = os.path.getsize(compressed_file_path)
        reduction = (1.0 - (comp_size / orig_size)) * 100
        print(f"[+] Compressed size: {comp_size / 1024**2:.2f} MB (vs original {orig_size / 1024**2:.2f} MB, reduced by {reduction:.1f}%)")

    # Hugging Face Upload
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("[WARNING] HF_TOKEN is not set in the environment variables. Skipping upload step.")
        print(f"[+] Compressed output has been saved locally at: {compressed_file_path}")
        return

    try:
        api = HfApi(token=hf_token)
        print(f"[*] Creating private repository on Hugging Face: {repo_name}...")
        
        # Determine username/org if needed, or upload directly
        # create_repo creates the repo if it does not exist
        api.create_repo(
            repo_id=repo_name,
            private=False,
            repo_type="dataset",
            exist_ok=True
        )

        print(f"[*] Uploading compressed parquet file to Hugging Face Hub...")
        api.upload_file(
            path_or_fileobj=compressed_file_path,
            path_in_repo="sim_ticks.parquet",
            repo_id=repo_name,
            repo_type="dataset"
        )
        print(f"[+] Successfully uploaded to Hugging Face Hub dataset: https://huggingface.co/datasets/{repo_name}")
    except Exception as e:
        print(f"[!] Error during Hugging Face Upload: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ZSTD Parquet Compressor and Hugging Face Uploader")
    parser.add_argument("--path", type=str, required=True, help="Path to local parquet file or cache directory")
    parser.add_argument("--repo", type=str, required=True, help="HF Hub dataset repository name (e.g. org/repo)")
    args = parser.parse_args()

    compress_and_upload(args.path, args.repo)
