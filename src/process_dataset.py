import json
import os
import sys
from tqdm import tqdm

# Allow importing from src/
sys.path.append(os.getcwd())
from src.feature_extractor import ChessLogicEngine
from config import close_engine

def process_dataset(input_path: str, output_path: str):
    """
    Reads raw_dataset.jsonl and uses ChessLogicEngine to add tactical markers.
    """
    if not os.path.exists(input_path):
        print(f"Input file {input_path} not found.")
        return

    extractor = ChessLogicEngine(depth=12)
    processed_entries = []

    # Read raw data
    with open(input_path, "r") as f:
        lines = f.readlines()

    print(f"Enriching {len(lines)} entries with tactical logic...")
    
    # Using tqdm for progress tracking
    for line in tqdm(lines):
        try:
            data = json.loads(line)
            fen = data.get("fen")
            move_played = data.get("move_played")
            
            # Enrich with ChessLogicEngine
            # We skip 'good' moves for tactical marker extraction for now as the 
            # current ChessLogicEngine is optimized for 'blunder' analysis, 
            # but it works for both.
            logic_packet = extractor.analyze_blunder(fen, move_played)
            
            # Merge original data with enriched tactical markers
            # (We keep elo and game_id from original)
            enriched_entry = {
                **data,
                "tactical_markers": logic_packet.get("tactical_markers", {}),
                "centipawn_loss": logic_packet.get("centipawn_loss", 0)
            }
            processed_entries.append(enriched_entry)
        except Exception as e:
            # print(f"Error processing entry: {e}")
            continue

    # Save enriched data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        for entry in processed_entries:
            f.write(json.dumps(entry) + "\n")

    print(f"Saved {len(processed_entries)} enriched logic packets to {output_path}")
    close_engine()

if __name__ == "__main__":
    input_file = "data/processed/raw_dataset.jsonl"
    output_file = "data/processed/logic_packets.jsonl"
    process_dataset(input_file, output_file)
