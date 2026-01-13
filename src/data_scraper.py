import os
import json
import random
import sys
import argparse
import time
import requests
from requests.exceptions import RequestException, ConnectionError, ReadTimeout
import urllib3.exceptions
import berserk
import chess
import chess.engine
from dotenv import load_dotenv
from typing import List, Dict, Any

# Load environment variables
load_dotenv()

CACHE_FILE = "data/users_cache.json"

# Fix path to allow importing config from root
sys.path.append(os.getcwd())
try:
    from config import get_engine, close_engine
except ImportError:
    # Fallback if running from src/
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import get_engine, close_engine

def get_client():
    token = os.getenv("LICHESS_TOKEN")
    session = berserk.TokenSession(token) if token else berserk.Session()
    return berserk.Client(session=session)

def handle_rate_limit(func, *args, **kwargs):
    """Execute a function with rate limit handling (429) and robust error handling."""
    max_retries = 5
    retry_delay = 60
    
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except berserk.exceptions.ResponseError as e:
            if e.status_code == 429:
                print(f"Rate limit reached (429). Waiting {retry_delay} seconds...")
                time.sleep(retry_delay)
                print("Resuming...")
            else:
                raise e
        except (ConnectionError, ReadTimeout, urllib3.exceptions.ProtocolError) as e:
            print(f"Network error: {e}. Waiting {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
            time.sleep(retry_delay)
        except Exception as e:
            # Check string for generic connection errors derived from berserk/requests bubbling
            if "Connection" in str(e) or "timed out" in str(e):
                 print(f"Connection-related error: {e}. Waiting {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                 time.sleep(retry_delay)
            else:
                 raise e
    
    print("Max retries exceeded for network operation.")
    return [] # Or raise, but returning empty allows scraper to move on if possible

def get_team_members_generator(client, team_id: str = "lichess-swiss"):
    """Yield members from a public team indefinitely (or until exhausted)."""
    # 1. Try Cache First
    if os.path.exists(CACHE_FILE):
        print(f"Found cache file: {CACHE_FILE}")
        try:
            with open(CACHE_FILE, "r") as f:
                cached_users = json.load(f)
            if cached_users:
                print(f"Loaded {len(cached_users)} users from cache. shuffling...")
                random.shuffle(cached_users)
                for user in cached_users:
                    yield user
                return
        except Exception as e:
            print(f"Error reading cache: {e}")

    # 2. Fetch from API if no cache
    print(f"Fetching members from team '{team_id}'...")
    fetched_users = []
    
    try:
        iterator = client.teams.get_members(team_id)
        while True:
            try:
                member = next(iterator)
                uid = member['id']
                yield uid
                
                fetched_users.append(uid)
                # Periodically save if we have a lot (e.g. every 1000)
                if len(fetched_users) % 1000 == 0:
                     print(f"Caching {len(fetched_users)} users so far...")
                     with open(CACHE_FILE, "w") as f:
                         json.dump(fetched_users, f)
                
            except StopIteration:
                break
            except berserk.exceptions.ResponseError as e:
                if e.status_code == 429:
                    print("Rate limit reached (429). Waiting 60 seconds...")
                    time.sleep(60)
                    continue
                raise e
            except Exception as e:
                if "Connection" in str(e) or "timed out" in str(e):
                     print(f"Connection error fetching members: {e}. Waiting 60 seconds...")
                     time.sleep(60)
                     continue
                
                print(f"Error fetching team members: {e}")
                break
                 
    except Exception as e:
        print(f"Error initializing team fetch: {e}")
        fallback = ["Hikaru", "MagnusCarlsen", "DrNykterstein", "EricRosen"]
        for user in fallback:
            yield user
            
    # Final save of whatever we got
    if fetched_users:
        print(f"Saving {len(fetched_users)} users to cache: {CACHE_FILE}")
        try:
            with open(CACHE_FILE, "w") as f:
                json.dump(fetched_users, f)
        except Exception as e:
            print(f"Error saving cache: {e}")

def fetch_games(client, username: str, max_games: int = 5) -> List[Dict[str, Any]]:
    """Fetch recent games for a user."""
    games = []
    try:
        def _call_api():
            return client.games.export_by_player(
                username, 
                max=max_games,
                opening=True,
                literate=True
            )
        fetched = handle_rate_limit(_call_api)
        if fetched:
            for game in fetched:
                games.append(game)
    except Exception as e:
        pass
    return games

def process_game(game_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Process game JSON directly."""
    players = game_data.get('players', {})
    white_data = players.get('white', {})
    black_data = players.get('black', {})
    
    try:
        white_elo = int(white_data.get('rating', 0))
        black_elo = int(black_data.get('rating', 0))
    except ValueError:
        return []

    if not ((1200 <= white_elo <= 3500) or (1200 <= black_elo <= 3500)):
        return []

    dataset_entries = []
    board = chess.Board()
    moves_str = game_data.get('moves', '')
    if not moves_str:
        return []
    
    moves = moves_str.split()
    prev_score = None
    prev_pv = None 
    
    try:
        engine = get_engine()
    except Exception as e:
        print(f"Error loading engine: {e}")
        return []

    for move_str in moves:
        try:
            move = board.parse_san(move_str)
        except ValueError:
            try:
                move = board.push_uci(move_str)
                board.pop() 
            except:
                break

        turn = board.turn
        mover_elo = white_elo if turn == chess.WHITE else black_elo
        
        if (1200 <= mover_elo <= 3500):
            # Move analysis
            if prev_score is None:
                try:
                    info = engine.analyse(board, chess.engine.Limit(time=0.05))
                    sc = info["score"].white()
                    if sc.is_mate(): 
                        prev_score = 100.0 if sc.mate() > 0 else -100.0
                    else: 
                        prev_score = sc.score() / 100.0
                    prev_pv = [m.uci() for m in info.get("pv", [])]
                except:
                    prev_score = None
                    prev_pv = None

            # Check if this move is a "Good Move" (matches best move)
            # We compare played 'move' with 'prev_pv[0]' (the best move calculated BEFORE we played)
            is_good_move = False
            best_move_uci = prev_pv[0] if prev_pv else None
            
            if best_move_uci and move.uci() == best_move_uci:
                is_good_move = True

            board.push(move)
            
            try:
                info = engine.analyse(board, chess.engine.Limit(time=0.05))
                sc = info["score"].white()
                if sc.is_mate():
                     score_val = 100.0 if sc.mate() > 0 else -100.0
                else:
                     score_val = sc.score() / 100.0
                new_pv = [m.uci() for m in info.get("pv", [])]
            except:
                score_val = None
                new_pv = None
            
            if prev_score is not None and score_val is not None:
                diff = score_val - prev_score
                
                # Check for Blunder
                is_blunder = False
                if turn == chess.WHITE:
                     if diff < -1.5: is_blunder = True
                else:
                     if diff > 1.5: is_blunder = True
                
                # Logic to save entry
                entry_type = None
                if is_blunder:
                    entry_type = "blunder"
                elif is_good_move:
                    entry_type = "good"
                
                if entry_type:
                    # Get FEN before move
                    board.pop() 
                    fen_before = board.fen()
                    board.push(move)
                    
                    dataset_entries.append({
                        "type": entry_type,
                        "fen": fen_before,
                        "move_played": move.uci(),
                        "prev_eval": prev_score,
                        "new_eval": score_val,
                        "elo": mover_elo,
                        "game_id": game_data.get('id'),
                        "best_pv": prev_pv, 
                        "continuation_pv": new_pv
                    })
            
            prev_score = score_val
            prev_pv = new_pv
        else:
            board.push(move)
            prev_score = None
            prev_pv = None 
            
    return dataset_entries

def main():
    parser = argparse.ArgumentParser(description="Stockfish LLM Data Scraper")
    parser.add_argument("--total-games", type=int, default=100, help="Total number of games to process")
    parser.add_argument("--output", default="data/processed/raw_dataset.jsonl", help="Output JSONL file")
    args = parser.parse_args()

    client = get_client()
    user_generator = get_team_members_generator(client)
    
    all_entries = []
    games_processed = 0
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    print(f"Starting scrape. Target: {args.total_games} games processed.")
    
    try:
        for user in user_generator:
            if games_processed >= args.total_games:
                break
                
            print(f"Processing user: {user} [Games: {games_processed}/{args.total_games}, Entries: {len(all_entries)}]")
            
            # Use small batch for diversity
            games = fetch_games(client, user, max_games=5)
            
            if not games:
                continue

            for game_data in games:
                if games_processed >= args.total_games:
                    break
                    
                try:
                    entries = process_game(game_data)
                    all_entries.extend(entries)
                    games_processed += 1
                except Exception as e:
                    print(f"Error processing game {game_data.get('id')}: {e}")
                    
    except KeyboardInterrupt:
        print("\nScrape interrupted. Saving progress...")
    
    print(f"Scrape complete. Processed {games_processed} games.")
    print(f"Saving {len(all_entries)} collected entries to {args.output}...")
    
    with open(args.output, "w") as f:
        for item in all_entries:
            f.write(json.dumps(item) + "\n")

    try:
        close_engine()
    except Exception as e:
        print(f"Error closing engine: {e}")

if __name__ == "__main__":
    main()
