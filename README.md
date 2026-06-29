# Vectorized CLOB Simulation Engine

A high-performance, stateless Continuous Limit Order Book (CLOB) matching engine designed for deterministic price-discovery simulation of up to 1 billion bots. Developed by **That-Tech-Geek**.

## Features

- **Memory-Mapped SSD Mappings**: Processes up to 1 billion bot states on-disk (`states.mmap` and `cohorts.mmap`) using `numpy.memmap` to lazy-page data without volatile RAM exhaustion.
- **Numba Parallel JIT Kernels**: Employs parallel Numba loops with fastmath compilation to execute valuation updates and order size generations in contiguous 10-million-bot chunks.
- **Strict FIFO Price-Time Priority**: Maintains an active price book of deques for bids and asks, matching simulated aggressive market orders (submitted by Entropy cohorts and a deterministic 5% of Momentum cohorts) against resting limit orders.
- **Streaming Parquet Output**: Streams tick data directly to a Hugging Face `datasets`-compatible Parquet file with SNAPPY compression.
- **Free Tier Storage Guardian**: Runs a background daemon thread that halts the engine clean when storage hits a 4.3 GB threshold.
- **Forced Position Liquidation**: Executes a "Square Off" clearing routine upon shutdown, netting aggregate inventories and recording the transaction.
- **Zstandard Compression**: Compresses files via Zstandard and uploads directly to the Hugging Face Hub.

## Architecture

The engine runs as a 6-phase state machine orchestrated by a single `Makefile`:

```mermaid
graph TD
    A[Phase 0: Memory-Mapped Bot Allocation] --> B[Phase 1: Valuation Update & Tick Grid Bucketing]
    B --> C[Phase 2: CLOB Matching Engine FIFO]
    C --> D[Phase 3: High-Frequency Parquet Streaming]
    D --> E[Phase 4: Free Tier Guardian Monitoring]
    E --> F[Phase 5: Square Off & Forced Liquidation]
    F --> G[Phase 6: ZSTD Compression & Hugging Face Upload]
```

## How to Run

### Installation

Install requirements:
```bash
pip install numpy numba pyarrow huggingface_hub
```

### Execution

Run the simulation stack using the provided Makefile:
```bash
make run
```

Or run the components directly:
```bash
# Run simulation
python clob_engine.py --bots 1e7 --tick_ms 10 --target_gb 4.3

# Compress and upload to HF Hub
python upload_to_hf.py --path ./local_sim_cache/ --repo username/ipo-discovery-run

# Cleanup files
python square_off_cleanup.py --path ./local_sim_cache --force
```

## Options

- `--bots`: Total number of simulated bots (default: `1e6`).
- `--tick_ms`: Tick interval in milliseconds (default: `10`).
- `--target_gb`: Local cache size limit in GB (default: `4.3`).
- `--output_dir`: Output directory path (default: `./local_sim_cache`).

## Author

Project maintained and developed by **That-Tech-Geek**.
