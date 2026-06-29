import os
import shutil
import argparse
import time

def cleanup_workspace(output_dir, force=False):
    print(f"[*] Starting cleanup sequence in output directory: {output_dir}")
    
    files_to_delete = ["states.mmap", "cohorts.mmap", "sim_ticks.parquet", "sim_ticks_compressed.parquet"]
    
    for f in files_to_delete:
        fp = os.path.join(output_dir, f)
        if os.path.exists(fp):
            print(f"[*] Attempting to delete: {fp}")
            # Try to delete multiple times in case of lingering Windows file locks
            success = False
            for attempt in range(5):
                try:
                    os.remove(fp)
                    print(f"[+] Successfully deleted: {fp}")
                    success = True
                    break
                except Exception as e:
                    print(f"[!] Attempt {attempt+1} failed to delete {f}: {e}")
                    time.sleep(1.0)
            if not success and not force:
                print(f"[!] Warning: Could not delete {f} due to persistent file lock.")

    # Remove temporary directories if empty or forced
    if force and os.path.exists(output_dir):
        print(f"[*] Force removing output cache directory: {output_dir}")
        try:
            shutil.rmtree(output_dir)
            print("[+] Successfully purged workspace directory.")
        except Exception as e:
            print(f"[!] Error force removing directory: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulation cache workspace cleanup")
    parser.add_argument("--path", type=str, default="./local_sim_cache", help="Path to local cache directory")
    parser.add_argument("--force", action="store_true", help="Force deep purge")
    args = parser.parse_args()

    cleanup_workspace(args.path, args.force)
