from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import chess
import chess.engine
from src.feature_extractor import get_move_diff
from src.config import get_engine
import os

# Placeholder for LLM import to avoid hard crash if dependencies missing
try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False
    print("Unsloth not installed. AI explanation will be mocked.")

app = FastAPI(title="Stockfish-LLM API")

class AnalysisRequest(BaseModel):
    fen: str
    move_played: str # UCI format e.g. "e2e4"

class AnalysisResponse(BaseModel):
    engine_eval: float
    best_move: str
    user_move: str
    logic_packet: dict
    explanation: str

# Global model
model = None
tokenizer = None

@app.on_event("startup")
async def startup_event():
    global model, tokenizer
    if UNSLOTH_AVAILABLE:
        # Load model logic here
        # For now, we assume a base model or fine-tuned path
        model_name = "unsloth/llama-3-8b-instruct-bnb-4bit" 
        # In real usage, this would point to the fine-tuned adapter if available
        # model_name = "path/to/lora_model" 
        try:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(model)
            print("LLM Loaded successfully.")
        except Exception as e:
            print(f"Failed to load LLM: {e}")
            UNSLOTH_AVAILABLE = False

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_move(req: AnalysisRequest):
    try:
        board = chess.Board(req.fen)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid FEN string")

    # 1. Get Best Move using Stockfish
    engine = get_engine()
    limit = chess.engine.Limit(time=0.5) # Fast analysis for API
    result = engine.play(board, limit)
    best_move = result.move.uci()
    
    # 2. Extract Features
    # get_move_diff(fen, move_played, best_move)
    packet = get_move_diff(req.fen, req.move_played, best_move)
    
    # 3. Generate Explanation
    explanation = "LLM inference unavailable."
    
    if UNSLOTH_AVAILABLE and model and tokenizer:
        # Prepare Prompt
        instruction = "Explain the mistake in this chess position based on the provided logic packet."
        input_text = f"FEN: {req.fen}\nUser Move: {req.move_played}\nBest Move: {best_move}\nLogic: {packet}"
        
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=128, use_cache=True)
        explanation = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        # Cleanup response to remove prompt if needed
        explanation = explanation.split("### Response:")[-1].strip()
    
    return AnalysisResponse(
        engine_eval=packet["score_played"], # Score of the move played
        best_move=best_move,
        user_move=req.move_played,
        logic_packet=packet,
        explanation=explanation
    )

if __name__ == "__main__":
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=True)
