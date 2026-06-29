import os
import unittest
import numpy as np
import shutil
import tempfile
import gc
import pyarrow.parquet as pq
from clob_engine import (
    CLOBEngine,
    CLOBBook,
    NUM_LEVELS,
    PRICE_LEVELS,
    TICK_SIZE,
    init_states_kernel,
    update_and_generate_orders_kernel,
    apply_clearing_kernel
)

class TestCLOBEngine(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.num_bots = 1000
        self.engine = CLOBEngine(
            num_bots=self.num_bots,
            tick_interval_ms=5,
            target_gb=0.001,  # 1MB limit for testing
            output_dir=self.test_dir
        )

    def tearDown(self):
        # Close Parquet writer if open
        if hasattr(self, 'engine') and self.engine is not None:
            if getattr(self.engine, 'parquet_writer', None) is not None:
                try:
                    self.engine.parquet_writer.close()
                except Exception:
                    pass
            # Delete references to memory maps to close file handles
            if hasattr(self.engine, 'states'):
                self.engine.states = None
            if hasattr(self.engine, 'cohorts'):
                self.engine.cohorts = None
        
        # Explicit garbage collection to release file handles under Windows
        gc.collect()
        
        # Clean up temporary directory
        if os.path.exists(self.test_dir):
            try:
                shutil.rmtree(self.test_dir)
            except Exception as e:
                print(f"Error cleaning up test directory: {e}")

    def test_mmap_initialization(self):
        self.engine.initialize_memory_maps()
        
        # Verify file existence
        self.assertTrue(os.path.exists(self.engine.states_path))
        self.assertTrue(os.path.exists(self.engine.cohorts_path))

        # Verify shapes and types
        self.assertEqual(self.engine.states.shape, (self.num_bots, 6))
        self.assertEqual(self.engine.cohorts.shape, (self.num_bots, 1))
        self.assertEqual(self.engine.states.dtype, np.float32)
        self.assertEqual(self.engine.cohorts.dtype, np.uint8)

        # Verify cohort distribution is valid
        cohort_counts = np.bincount(self.engine.cohorts[:, 0])
        self.assertEqual(sum(cohort_counts), self.num_bots)

    def test_numba_kernels(self):
        self.engine.initialize_memory_maps()
        
        # Generate output arrays
        out_prices = np.zeros(self.num_bots, dtype=np.float32)
        out_sizes = np.zeros(self.num_bots, dtype=np.float32)
        out_bin_indices = np.zeros(self.num_bots, dtype=np.int32)
        out_at_market = np.zeros(self.num_bots, dtype=np.bool_)

        # Run kernel
        update_and_generate_orders_kernel(
            self.engine.states,
            self.engine.cohorts,
            self.engine.settle_price,
            0.0001,
            TICK_SIZE,
            50.0,  # PRICE_MIN
            NUM_LEVELS,
            out_prices,
            out_sizes,
            out_bin_indices,
            out_at_market
        )

        # Verify sizes are positive and indices are inside range
        self.assertTrue(np.all(out_sizes >= 0.0))
        self.assertTrue(np.all(out_bin_indices >= 0))
        self.assertTrue(np.all(out_bin_indices < NUM_LEVELS))

    def test_clob_book_fifo(self):
        book = CLOBBook()
        level_idx = 1000  # Some middle index
        
        # Add passive orders from tick 1 and tick 2
        book.add_volume(level_idx, 100.0, tick_seq_id=1)
        book.add_volume(level_idx, 200.0, tick_seq_id=2)

        # Total resting volume should be 300.0
        self.assertEqual(book.get_resting_volume(level_idx), 300.0)

        # Drain 50.0 - should reduce the first slice (tick 1) to 50.0
        drained_1 = book.drain_volume(level_idx, 50.0)
        self.assertEqual(drained_1, 50.0)
        self.assertEqual(book.get_resting_volume(level_idx), 250.0)
        self.assertEqual(book.levels[level_idx][0][0], 50.0)

        # Drain another 100.0 - should fully consume tick 1 (50.0) and partial tick 2 (50.0)
        drained_2 = book.drain_volume(level_idx, 100.0)
        self.assertEqual(drained_2, 100.0)
        self.assertEqual(book.get_resting_volume(level_idx), 150.0)
        # Tick 1 slice should be gone, front slice should be tick 2 with size 150.0
        self.assertEqual(len(book.levels[level_idx]), 1)
        self.assertEqual(book.levels[level_idx][0][0], 150.0)
        self.assertEqual(book.levels[level_idx][0][1], 2)

    def test_tick_processing(self):
        self.engine.initialize_memory_maps()
        
        # Execute single tick
        bid, ask, settle, volume = self.engine.process_tick()
        
        # Settle price should be valid float
        self.assertTrue(isinstance(settle, float))
        self.assertTrue(bid <= settle <= ask or (bid == 0.0 or ask == 0.0))
        self.assertTrue(volume >= 0)

    def test_forced_square_off(self):
        self.engine.initialize_memory_maps()
        
        # Artificially set inventories for bots to verify netting
        self.engine.states[:, 2] = 10.0  # All bots have 10 units of inventory
        
        # Generate some bid/ask volumes to avoid division by zero or missing prices
        self.engine.bid_book.add_volume(500, 1000.0, tick_seq_id=1)
        self.engine.ask_book.add_volume(1500, 1000.0, tick_seq_id=1)
        
        # Run square-off
        self.engine.execute_square_off()
        
        # Confirm that the last entry written to the parquet cache file has a timestamp of -1
        self.engine.parquet_writer.close()
        self.engine.parquet_writer = None
        
        table = pq.read_table(self.engine.parquet_path)
        last_row = table.to_pandas().iloc[-1]
        self.assertEqual(last_row["timestamp_ns"], -1)
        self.assertEqual(last_row["trade_volume"], self.num_bots * 10.0)

if __name__ == "__main__":
    unittest.main()
