run:
	python clob_engine.py --bots 1e7 --tick_ms 10 --target_gb 4.3
	python upload_to_hf.py --path ./local_sim_cache/ --repo ipo-discovery-run
	python square_off_cleanup.py --path ./local_sim_cache --force
