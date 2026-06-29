import os
import sys
import time
import argparse
import threading
import numpy as np
import numba
import pyarrow as pa
import pyarrow.parquet as pq

# Permissible price grid parameters
PRICE_MIN = 50.0
PRICE_MAX = 150.0
TICK_SIZE = 0.05
NUM_LEVELS = int(round((PRICE_MAX - PRICE_MIN) / TICK_SIZE)) + 1
PRICE_LEVELS = np.round(PRICE_MIN + np.arange(NUM_LEVELS) * TICK_SIZE, 2)

@numba.njit(parallel=True, fastmath=True)
def init_states_kernel(states, cohorts, base_price):
    n = len(states)
    for i in numba.prange(n):
        # cohorts: 0=HFT, 1=Momentum, 2=Value, 3=Entropy
        c = cohorts[i, 0]
        
        # V_prior
        if c == 0:  # HFT
            states[i, 0] = base_price * (1.0 + np.random.normal(0, 0.001))
        elif c == 1:  # Momentum
            states[i, 0] = base_price * (1.0 + np.random.normal(0, 0.02))
        elif c == 2:  # Value
            states[i, 0] = base_price * (1.0 + np.random.normal(0, 0.05))
        else:  # Entropy
            states[i, 0] = base_price * (1.0 + np.random.normal(0, 0.1))
            
        # gamma (risk aversion / trade size multiplier)
        if c == 0:  # HFT
            states[i, 1] = np.random.uniform(0.01, 0.05)
        else:
            states[i, 1] = np.random.uniform(0.001, 0.01)
            
        # inventory
        states[i, 2] = 0.0
        
        # cash
        states[i, 3] = 100000.0  # Large cash buffer
        
        # momentum_trail
        states[i, 4] = base_price
        
        # time_horizon
        if c == 0:  # HFT
            states[i, 5] = np.random.uniform(0.1, 1.0)
        else:
            states[i, 5] = np.random.uniform(1.0, 10.0)

@numba.njit(parallel=True, fastmath=True)
def update_and_generate_orders_kernel(
    states, cohorts, last_settle_price, risk_free_rate, tick_size, price_min, num_levels,
    out_prices, out_sizes, out_bin_indices, out_at_market
):
    n = len(states)
    for i in numba.prange(n):
        c = cohorts[i, 0]
        v_prior = states[i, 0]
        gamma = states[i, 1]
        cash = states[i, 3]
        momentum_trail = states[i, 4]
        time_horizon = states[i, 5]

        # 1. Valuation Update
        if c == 1:  # Momentum
            v_prior += 0.15 * (last_settle_price - momentum_trail)
            momentum_trail = last_settle_price
        elif c == 3:  # Entropy
            # Poisson clock event simulator (lambda = 0.001)
            # Probability of mutation in one tick is 1 - e^-lambda ≈ 0.001
            # Deterministic pseudo-randomness based on bot index and last price for consistency
            seed = (i * 1103515245 + int(last_settle_price * 100)) & 0x7fffffff
            rand_val = seed / 2147483647.0
            if rand_val > 0.999:
                v_prior *= (1.0 + np.random.normal(0, 0.002))
        elif c == 0:  # HFT
            # HFT valuations hug the spread
            v_prior = last_settle_price * (1.0 + np.random.normal(0, 0.0002))

        # In-place state update
        states[i, 0] = v_prior
        states[i, 4] = momentum_trail

        # 2. Raw Order Generation
        p_limit = v_prior / ((1.0 + risk_free_rate) ** time_horizon)
        p_limit_rounded = np.round(p_limit / tick_size) * tick_size

        # Clamp price to acceptable grid bounds
        if p_limit_rounded < price_min:
            p_limit_rounded = price_min
        elif p_limit_rounded > price_min + (num_levels - 1) * tick_size:
            p_limit_rounded = price_min + (num_levels - 1) * tick_size

        denom = p_limit_rounded - last_settle_price
        if denom < 0:
            denom = -denom
        if denom < 0.01:
            denom = 0.01

        size = (cash * gamma) / denom
        if size < 0.0:
            size = 0.0

        out_prices[i] = p_limit_rounded
        out_sizes[i] = size
        
        # Grid digitizing
        bin_idx = int(np.round((p_limit_rounded - price_min) / tick_size))
        if bin_idx < 0:
            bin_idx = 0
        elif bin_idx >= num_levels:
            bin_idx = num_levels - 1
        out_bin_indices[i] = bin_idx

        # 3. Market Order Flag (Entropy and 5% of Momentum bots)
        is_mkt = False
        if c == 3:  # Entropy
            is_mkt = True
        elif c == 1:  # Momentum
            # Deterministic selection using a stable LCG hash
            seed_mkt = (i * 1103515245 + 12345) & 0x7fffffff
            rand_val_mkt = seed_mkt / 2147483647.0
            if rand_val_mkt < 0.05:
                is_mkt = True
        out_at_market[i] = is_mkt

@numba.njit(parallel=True, fastmath=True)
def apply_clearing_kernel(
    states, cohorts, fill_ratio_buy, fill_ratio_sell, exec_price_buy, exec_price_sell,
    last_settle_price, risk_free_rate, tick_size, price_min, num_levels
):
    n = len(states)
    for i in numba.prange(n):
        c = cohorts[i, 0]
        v_prior = states[i, 0]
        gamma = states[i, 1]
        inventory = states[i, 2]
        cash = states[i, 3]
        time_horizon = states[i, 5]

        # Check if the bot submitted a market order in this tick
        is_mkt = False
        if c == 3:
            is_mkt = True
        elif c == 1:
            seed_mkt = (i * 1103515245 + 12345) & 0x7fffffff
            rand_val_mkt = seed_mkt / 2147483647.0
            if rand_val_mkt < 0.05:
                is_mkt = True

        if is_mkt:
            p_limit = v_prior / ((1.0 + risk_free_rate) ** time_horizon)
            p_limit_rounded = np.round(p_limit / tick_size) * tick_size
            
            # Recompute size
            denom = p_limit_rounded - last_settle_price
            if denom < 0:
                denom = -denom
            if denom < 0.01:
                denom = 0.01
            size = (cash * gamma) / denom
            if size < 0.0:
                size = 0.0

            if p_limit_rounded > last_settle_price:
                # Market Buy
                filled = size * fill_ratio_buy
                inventory += filled
                cash -= filled * exec_price_buy
            elif p_limit_rounded < last_settle_price:
                # Market Sell
                filled = size * fill_ratio_sell
                inventory -= filled
                cash += filled * exec_price_sell

            states[i, 2] = inventory
            states[i, 3] = cash

# Book levels are queues of slices: list of list of [volume, tick_seq_id]
class CLOBBook:
    def __init__(self):
        # We use simple lists to hold queues of slices for each level
        self.levels = [[] for _ in range(NUM_LEVELS)]

    def add_volume(self, bin_idx, volume, tick_seq_id):
        if volume > 0:
            self.levels[bin_idx].append([volume, tick_seq_id])

    def get_resting_volume(self, bin_idx):
        return sum(slice_info[0] for slice_info in self.levels[bin_idx])

    def drain_volume(self, bin_idx, needed_volume):
        # Drains volume from the front of the queue (FIFO)
        drained = 0.0
        queue = self.levels[bin_idx]
        while queue and needed_volume > 0:
            head = queue[0]
            if head[0] <= needed_volume:
                drained += head[0]
                needed_volume -= head[0]
                queue.pop(0)
            else:
                drained += needed_volume
                head[0] -= needed_volume
                needed_volume = 0.0
                break
        return drained

class CLOBEngine:
    def __init__(self, num_bots, tick_interval_ms=10, target_gb=4.3, output_dir="./local_sim_cache"):
        self.num_bots = int(num_bots)
        self.tick_interval_ms = tick_interval_ms
        self.target_bytes = int(target_gb * 1024**3)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.states_path = os.path.join(self.output_dir, "states.mmap")
        self.cohorts_path = os.path.join(self.output_dir, "cohorts.mmap")
        self.parquet_path = os.path.join(self.output_dir, "sim_ticks.parquet")

        self.states = None
        self.cohorts = None
        self.settle_price = 100.0
        self.tick_seq_id = 0
        self.parquet_writer = None
        self.stop_requested = False

        self.bid_book = CLOBBook()
        self.ask_book = CLOBBook()

    def initialize_memory_maps(self):
        print(f"[*] Allocating state arrays for {self.num_bots} bots on SSD...")
        
        # cohorts.mmap: shape (N, 1), uint8
        self.cohorts = np.memmap(
            self.cohorts_path,
            dtype=np.uint8,
            mode="w+",
            shape=(self.num_bots, 1)
        )
        # Assign cohorts: 10% HFT (0), 40% Momentum (1), 30% Value (2), 20% Entropy (3)
        # Using a structured random allocation
        print("[*] Setting cohort classes...")
        np.random.seed(42)
        choices = np.random.choice([0, 1, 2, 3], size=self.num_bots, p=[0.1, 0.4, 0.3, 0.2])
        self.cohorts[:, 0] = choices
        self.cohorts.flush()

        # states.mmap: shape (N, 6), float32
        self.states = np.memmap(
            self.states_path,
            dtype=np.float32,
            mode="w+",
            shape=(self.num_bots, 6)
        )
        print("[*] Initializing valuation parameters...")
        init_states_kernel(self.states, self.cohorts, self.settle_price)
        self.states.flush()
        print("[+] Memory-mapped arrays successfully written.")

    def start_guardian_thread(self):
        def monitor_disk():
            while not self.stop_requested:
                time.sleep(1.0)
                # Compute total size of output directory
                total_size = 0
                for dirpath, _, filenames in os.walk(self.output_dir):
                    for f in filenames:
                        fp = os.path.join(dirpath, f)
                        if os.path.exists(fp):
                            total_size += os.path.getsize(fp)
                if total_size >= self.target_bytes:
                    print(f"\n[!] Guardian Triggered: Local cache size reached {total_size / 1024**3:.2f} GB. Halting simulation.")
                    self.stop_requested = True
                    break
        t = threading.Thread(target=monitor_disk, daemon=True)
        t.start()

    def process_tick(self):
        self.tick_seq_id += 1
        
        # Temp buffers for chunk computations
        chunk_size = 10000000  # 10 million bots per chunk
        num_chunks = int(np.ceil(self.num_bots / chunk_size))

        global_bid_vols = np.zeros(NUM_LEVELS, dtype=np.float64)
        global_ask_vols = np.zeros(NUM_LEVELS, dtype=np.float64)
        total_mkt_buy_vol = 0.0
        total_mkt_sell_vol = 0.0

        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, self.num_bots)
            curr_chunk_size = end - start

            out_prices = np.zeros(curr_chunk_size, dtype=np.float32)
            out_sizes = np.zeros(curr_chunk_size, dtype=np.float32)
            out_bin_indices = np.zeros(curr_chunk_size, dtype=np.int32)
            out_at_market = np.zeros(curr_chunk_size, dtype=np.bool_)

            # Call Numba parallel compute kernel
            update_and_generate_orders_kernel(
                self.states[start:end],
                self.cohorts[start:end],
                self.settle_price,
                0.0001,  # Risk-free rate
                TICK_SIZE,
                PRICE_MIN,
                NUM_LEVELS,
                out_prices,
                out_sizes,
                out_bin_indices,
                out_at_market
            )

            # Vectorized aggregation using bincount
            is_passive = ~out_at_market
            is_passive_bid = is_passive & (out_prices < self.settle_price)
            is_passive_ask = is_passive & (out_prices > self.settle_price)

            is_mkt_buy = out_at_market & (out_prices > self.settle_price)
            is_mkt_sell = out_at_market & (out_prices < self.settle_price)

            chunk_bid_vols = np.bincount(out_bin_indices[is_passive_bid], weights=out_sizes[is_passive_bid], minlength=NUM_LEVELS)
            chunk_ask_vols = np.bincount(out_bin_indices[is_passive_ask], weights=out_sizes[is_passive_ask], minlength=NUM_LEVELS)

            global_bid_vols += chunk_bid_vols
            global_ask_vols += chunk_ask_vols

            total_mkt_buy_vol += np.sum(out_sizes[is_mkt_buy])
            total_mkt_sell_vol += np.sum(out_sizes[is_mkt_sell])

        # Step 4: Time Slicing into Book
        for level in range(NUM_LEVELS):
            if global_bid_vols[level] > 0:
                self.bid_book.add_volume(level, global_bid_vols[level], self.tick_seq_id)
            if global_ask_vols[level] > 0:
                self.ask_book.add_volume(level, global_ask_vols[level], self.tick_seq_id)

        # Step 5: CLOB Matching (Strict FIFO)
        executed_buy_qty = 0.0
        executed_sell_qty = 0.0
        trades_price_vol_sum = 0.0
        total_trades_qty = 0.0

        # Market Buy matching against Ask Book
        mkt_buy_remaining = total_mkt_buy_vol
        for level in range(NUM_LEVELS):
            if mkt_buy_remaining <= 0:
                break
            price = PRICE_LEVELS[level]
            if price <= self.settle_price:
                # Ask book starts above settle price
                continue
            
            resting_ask = self.ask_book.get_resting_volume(level)
            if resting_ask > 0:
                drained = self.ask_book.drain_volume(level, mkt_buy_remaining)
                mkt_buy_remaining -= drained
                executed_buy_qty += drained
                trades_price_vol_sum += price * drained
                total_trades_qty += drained

        # Market Sell matching against Bid Book
        mkt_sell_remaining = total_mkt_sell_vol
        for level in range(NUM_LEVELS - 1, -1, -1):
            if mkt_sell_remaining <= 0:
                break
            price = PRICE_LEVELS[level]
            if price >= self.settle_price:
                # Bid book starts below settle price
                continue

            resting_bid = self.bid_book.get_resting_volume(level)
            if resting_bid > 0:
                drained = self.bid_book.drain_volume(level, mkt_sell_remaining)
                mkt_sell_remaining -= drained
                executed_sell_qty += drained
                trades_price_vol_sum += price * drained
                total_trades_qty += drained

        # Settle Price calculation
        new_settle = self.settle_price
        if total_trades_qty > 0:
            new_settle = trades_price_vol_sum / total_trades_qty
            # Round to tick size
            new_settle = np.round(new_settle / TICK_SIZE) * TICK_SIZE

        # Post-Trade Clearing
        fill_ratio_buy = executed_buy_qty / total_mkt_buy_vol if total_mkt_buy_vol > 0 else 0.0
        fill_ratio_sell = executed_sell_qty / total_mkt_sell_vol if total_mkt_sell_vol > 0 else 0.0

        # Apply clearing updates in-place chunk-by-chunk
        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, self.num_bots)
            apply_clearing_kernel(
                self.states[start:end],
                self.cohorts[start:end],
                fill_ratio_buy,
                fill_ratio_sell,
                new_settle,  # Use settle price as clearing price execution
                new_settle,
                self.settle_price,
                0.0001,
                TICK_SIZE,
                PRICE_MIN,
                NUM_LEVELS
            )

        self.settle_price = new_settle

        # Compute best bid and best ask for reporting
        best_bid = 0.0
        for level in range(NUM_LEVELS - 1, -1, -1):
            if self.bid_book.get_resting_volume(level) > 0:
                best_bid = PRICE_LEVELS[level]
                break
        best_ask = 0.0
        for level in range(NUM_LEVELS):
            if self.ask_book.get_resting_volume(level) > 0:
                best_ask = PRICE_LEVELS[level]
                break

        # Flush state modifications to SSD
        self.states.flush()

        return best_bid, best_ask, self.settle_price, int(total_trades_qty)

    def write_tick_to_parquet(self, timestamp_ns, bid, ask, settle, volume):
        schema = pa.schema([
            ("timestamp_ns", pa.int64()),
            ("bid_price", pa.float32()),
            ("ask_price", pa.float32()),
            ("settle_price", pa.float32()),
            ("trade_volume", pa.int32())
        ])
        
        batch = pa.RecordBatch.from_arrays([
            pa.array([timestamp_ns], type=pa.int64()),
            pa.array([bid], type=pa.float32()),
            pa.array([ask], type=pa.float32()),
            pa.array([settle], type=pa.float32()),
            pa.array([volume], type=pa.int32())
        ], schema=schema)

        if self.parquet_writer is None:
            # Create write options with DELTA_BINARY_PACKED encoding for timestamps
            self.parquet_writer = pq.ParquetWriter(
                self.parquet_path,
                schema,
                compression="SNAPPY",
                use_dictionary=True
            )
        
        self.parquet_writer.write_batch(batch)

    def execute_square_off(self):
        print("\n[*] Initializing Forced Position Liquidation (Square Off)...")
        # Sum inventory chunk-by-chunk
        chunk_size = 10000000
        net_inventory = 0.0
        for i in range(0, self.num_bots, chunk_size):
            end = min(i + chunk_size, self.num_bots)
            net_inventory += np.sum(self.states[i:end, 2])

        print(f"[*] Net aggregate inventory position: {net_inventory:.2f} shares.")

        # Determine bid/ask
        best_bid = 0.0
        for level in range(NUM_LEVELS - 1, -1, -1):
            if self.bid_book.get_resting_volume(level) > 0:
                best_bid = PRICE_LEVELS[level]
                break
        best_ask = 0.0
        for level in range(NUM_LEVELS):
            if self.ask_book.get_resting_volume(level) > 0:
                best_ask = PRICE_LEVELS[level]
                break

        liq_price = self.settle_price
        if net_inventory > 0:
            # We must sell. Cross against resting bids.
            liq_price = best_bid if best_bid > 0 else self.settle_price
        elif net_inventory < 0:
            # We must buy. Cross against resting asks.
            liq_price = best_ask if best_ask > 0 else self.settle_price

        # Record the final liquidation trade
        timestamp_ns = -1
        self.write_tick_to_parquet(
            timestamp_ns,
            float(best_bid),
            float(best_ask),
            float(liq_price),
            int(abs(net_inventory))
        )
        print(f"[+] Final liquidation trade recorded at price {liq_price} for {abs(net_inventory):.2f} units.")

    def run_simulation(self):
        self.initialize_memory_maps()
        self.start_guardian_thread()

        print("[*] Entering execution cycle...")
        start_time = time.time_ns()
        
        try:
            while not self.stop_requested:
                # Real-time spacing
                time.sleep(self.tick_interval_ms / 1000.0)
                timestamp_ns = start_time + (self.tick_seq_id * self.tick_interval_ms * 1000000)

                bid, ask, settle, volume = self.process_tick()
                self.write_tick_to_parquet(timestamp_ns, bid, ask, settle, volume)

                if self.tick_seq_id % 100 == 0:
                    sys.stdout.write(f"\rTick: {self.tick_seq_id:06d} | Settle: {settle:07.2f} | B/A: {bid:07.2f}/{ask:07.2f} | Vol: {volume:05d}")
                    sys.stdout.flush()

        except KeyboardInterrupt:
            print("\n[!] User interrupted simulation.")
        finally:
            self.stop_requested = True
            # Execute forced square-off
            self.execute_square_off()
            # Safely flush & close writer
            if self.parquet_writer is not None:
                self.parquet_writer.close()
            print("[+] Simulation engine halted cleanly.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continuous Limit Order Book Simulation Engine")
    parser.add_argument("--bots", type=float, default=1e6, help="Number of simulated bots")
    parser.add_argument("--tick_ms", type=int, default=10, help="Tick interval in milliseconds")
    parser.add_argument("--target_gb", type=float, default=4.3, help="Max file storage quota in GB")
    parser.add_argument("--output_dir", type=str, default="./local_sim_cache", help="Output Cache Directory")
    args = parser.parse_args()

    engine = CLOBEngine(
        num_bots=args.bots,
        tick_interval_ms=args.tick_ms,
        target_gb=args.target_gb,
        output_dir=args.output_dir
    )
    engine.run_simulation()
