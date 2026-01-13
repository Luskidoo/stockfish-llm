import sys
import os
import multiprocessing
from dotenv import load_dotenv
import chess.engine

load_dotenv()

class Config:
    def __init__(self):
        self.STOCKFISH_PATH = os.getenv("STOCKFISH_PATH")
        if not self.STOCKFISH_PATH:
            if sys.platform == "win32":
                # Default expectation for Windows, though user should set env var
                self.STOCKFISH_PATH = "stockfish.exe" 
            else:
                self.STOCKFISH_PATH = "/usr/games/stockfish"

    def get_stockfish_path(self):
        return self.STOCKFISH_PATH

_engine_instance = None

def get_engine():
    global _engine_instance
    config = Config()
    if _engine_instance is None:
        try:
            _engine_instance = chess.engine.SimpleEngine.popen_uci(config.get_stockfish_path())
            # Configure threads based on available CPUs
            threads = max(1, multiprocessing.cpu_count() - 1) # Leave one for system
            _engine_instance.configure({"Threads": threads})
            # print(f"DEBUG: Stockfish configured with {threads} threads.")
        except FileNotFoundError:
            print(f"Stockfish not found at {config.get_stockfish_path()}. Please check your .env file or installation.")
            raise
    return _engine_instance

def close_engine():
    global _engine_instance
    if _engine_instance:
        _engine_instance.quit()
        _engine_instance = None
