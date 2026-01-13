import sys
import os

print("--- Starting Verification ---")

print("[1/5] Checking Imports...")
try:
    import chess
    import chess.engine
    import berserk
    import fastapi
    import uvicorn
    # unsloth might be missing locally, that's okay
    print("Core dependencies imported successfully.")
except ImportError as e:
    print(f"FAILED: Missing dependency: {e}")
    sys.exit(1)

print("[2/5] Checking Config and Stockfish...")
try:
    from src.config import get_engine, Config
    c = Config()
    print(f"Stockfish path: {c.get_stockfish_path()}")
    # We won't strictly fail if engine is missing, as user might need to install it still.
    if not os.path.exists(c.get_stockfish_path()):
        print(f"WARNING: Stockfish executable not found at {c.get_stockfish_path()}")
    else:
        print("Stockfish executable found.")
except Exception as e:
    print(f"FAILED: Config check error: {e}")

print("[3/5] Checking Data Scraper...")
try:
    from src.data_scraper import get_client
    # client = get_client() 
    # Validating import only
    print("Data Scraper module valid.")
except Exception as e:
    print(f"FAILED: Data Scraper import: {e}")

print("[4/5] Checking Feature Extractor...")
try:
    from src.feature_extractor import get_move_diff
    print("Feature Extractor module valid.")
except Exception as e:
    print(f"FAILED: Feature Extractor import: {e}")

print("[5/5] Checking App...")
try:
    from src.app import app
    print("App module valid.")
except Exception as e:
    print(f"FAILED: App import: {e}")

print("[6/6] Checking Synthetic Teacher...")
try:
    from src.synthetic_gen import SyntheticTeacher
    print("Synthetic Teacher module valid.")
except Exception as e:
    print(f"FAILED: Synthetic Teacher import: {e}")


print("--- Verification Complete ---")
