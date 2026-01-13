import chess
import chess.engine
import chess.pgn
from typing import Dict, List, Optional, Any
import copy
import sys
import os

# Adapt import for project structure
sys.path.append(os.getcwd())
try:
    from config import get_engine, Config
except ImportError:
    # Fallback to allow running from src/
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import get_engine, Config

class ChessLogicEngine:
    """
    The 'Truth Layer' of stockfish-llm. 
    Extracts objective tactical truths from board positions using Stockfish + Python-Chess.
    """
    
    def __init__(self, depth: int = 18):
        self.depth = depth
        self.piece_values = {
            chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, 
            chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
        }
        # We use the singleton engine from config to avoid spawning many processes
        self.engine = get_engine()

    def analyze_blunder(self, fen: str, move_played_uci: str, precomputed_pv: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Main Entry Point: Compares the User's Move vs. Stockfish's Best Move.
        """
        board = chess.Board(fen)
        
        # 1. Validate Move
        try:
            user_move = chess.Move.from_uci(move_played_uci)
            if user_move not in board.legal_moves:
                return {"error": "Illegal move provided"}
        except:
            return {"error": "Invalid UCI format"}

        # 2. Run Stockfish Analysis (if PV not provided or shallow)
        # If precomputed_pv is available, we can still run engine to get the Score/EvalDiff if not provided,
        # or just trust the inputs. The user prompt implies we want to USE this class, so let's run analysis.
        engine_data = self._get_engine_data(board)
        best_move = engine_data["best_move"]
        pv_line = engine_data["pv"]

        # Override with precomputed if strongly desired and valid?
        # For now, let's trust the live engine for "Truth Layer" consistency, 
        # unless we want to save time.

        # 3. Analyze the "Played" Reality
        board_user = board.copy()
        board_user.push(user_move)
        user_tactics = self._scan_tactics(board_user, user_move)

        # 4. Analyze the "Best Move" Reality (The Alternate Timeline)
        board_best = board.copy()
        board_best.push(best_move)
        best_tactics = self._scan_tactics(board_best, best_move)

        # 5. The "Crystal Ball": Trace the PV to find the Consequence
        # We simulate the PV to see if material is lost at the END of the line.
        pv_outcome = self._trace_pv_outcome(board, pv_line)
        
        # Calculate eval diff
        # We need score for user move too to get diff
        board.push(user_move)
        try:
            info_user = self.engine.analyse(board, chess.engine.Limit(time=0.05))
            score_user = info_user["score"].white().score(mate_score=10000)
            if board.turn == chess.BLACK: # The move just played was by White
                 score_user = score_user 
            else: # Move played by Black
                 score_user = -score_user
        except:
            score_user = None
        board.pop()
        
        # Adjust best score perspective
        best_score_perspective = engine_data["score"]
        if board.turn == chess.BLACK:
             best_score_perspective = -best_score_perspective

        eval_diff = 0
        if score_user is not None:
            eval_diff = best_score_perspective - score_user

        # 6. Construct the Logic Packet
        logic_packet = {
            "fen": fen,
            "move_played": move_played_uci,
            "best_move": best_move.uci(),
            "centipawn_loss": eval_diff,
            "principal_variation": [m.uci() for m in pv_line],
            "tactical_markers": {
                "user_blunder_flaws": user_tactics,    # e.g., "hung_piece"
                "best_move_benefits": best_tactics,    # e.g., "creates_fork"
                "pv_outcome": pv_outcome               # e.g., "material_loss_rook"
            }
        }
        
        return logic_packet

    def _get_engine_data(self, board: chess.Board) -> Dict:
        """
        Interacts with the Stockfish binary via singleton.
        """
        # Analyze current position (Pre-move)
        info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
        
        # Extract PV and Best Move
        pv = info.get("pv", [])
        best_move = pv[0] if pv else None
        
        # Fallback if no best move (rare/mate)
        if not best_move:
             # Just pick a legal move or handle error
             best_move = list(board.legal_moves)[0]

        score = info["score"].white().score(mate_score=10000)
        
        return {
            "best_move": best_move,
            "pv": pv,
            "score": score,
        }

    def _scan_tactics(self, board: chess.Board, last_move: chess.Move) -> List[str]:
        """
        Heuristic function to detect specific tactical patterns immediately after a move.
        """
        markers = []
        turn = board.turn # Side to move NEXT (the opponent of who just moved)
        opponent = not turn
        
        # A. Check for "Hanging Pieces" (undefended and attacked)
        # Did the move leave the piece itself hanging?
        dest_sq = last_move.to_square
        if board.is_attacked_by(turn, dest_sq) and not self._is_defended(board, dest_sq, opponent):
             markers.append("hung_piece_self")

        # B. Check for Checks
        if board.is_check():
            markers.append("delivers_check")

        # C. Check for Forks (Attacking 2+ pieces of value > pawn)
        # We look at the piece that just moved.
        attacks = board.attacks(dest_sq)
        valuable_targets = 0
        for sq in attacks:
            piece = board.piece_at(sq)
            if piece and piece.color == turn and piece.piece_type > chess.PAWN:
                valuable_targets += 1
        if valuable_targets >= 2:
            markers.append("fork_created")

        return markers

    def _trace_pv_outcome(self, board: chess.Board, pv: List[chess.Move]) -> Dict[str, Any]:
        """
        Walks down the Principal Variation (up to 5 moves) to calculate the net material change.
        This answers: "If I play the best move, what happens in the end?"
        """
        sim_board = board.copy()
        
        # Calculate initial material
        start_material = self._count_material(sim_board, sim_board.turn)
        
        # Play out the PV (limit to 6 plies / 3 full moves for clarity)
        limit = min(len(pv), 6)
        active_color = sim_board.turn
        
        for i in range(limit):
            sim_board.push(pv[i])
            
        # Calculate final material
        # We want to know net change for the player who started (active_color)
        end_material = self._count_material(sim_board, active_color)
        diff = end_material - start_material
        
        return {
            "net_material_change": diff,
            "pv_depth_analyzed": limit,
            "end_position_fen": sim_board.fen()
        }

    def _is_defended(self, board: chess.Board, square: int, color: bool) -> bool:
        """
        Checks if a square is defended by its own color.
        """
        return board.is_attacked_by(color, square)

    def _count_material(self, board: chess.Board, color: bool) -> int:
        """
        Simple material counter.
        """
        score = 0
        for piece_type, value in self.piece_values.items():
            score += len(board.pieces(piece_type, color)) * value
        return score

# --- Testing Block (Run this directly to verify logic) ---
if __name__ == "__main__":
    # Example: A famous blunder where White hangs a Queen
    # FEN: Position where White plays a bad move
    sample_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    
    # Let's pretend White plays Ke2?? (Bongcloud - extreme example)
    bad_move = "e1e2"
    
    try:
        extractor = ChessLogicEngine(depth=10) # Lower depth for quick test
        print("Initializing Engine analysis... (This uses CPU/Stockfish)")
        
        result = extractor.analyze_blunder(sample_fen, bad_move)
        
        import json
        print(json.dumps(result, indent=2))
        
        # Clean up
        from config import close_engine
        close_engine()
        
    except Exception as e:
        print(f"Error: {e}")
