import os
import json
import time
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class SyntheticTeacher:
    def __init__(self):
        self.provider = "openai" # Currently focusing on OpenAI for Batch API optimization
        self.model = os.getenv("SYNTHETIC_MODEL", "gpt-4o-mini")
        self.use_batch = os.getenv("USE_BATCH_API", "false").lower() == "true"
        self.client = self._init_client()

    def _init_client(self):
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment.")
        return OpenAI(api_key=api_key)

    def _get_system_prompt(self, move_type: str = "blunder"):
        if move_type == "good":
            return self._get_good_move_system_prompt()
        
        return (
            """### PERSONA
            You are a world-class Chess Grandmaster and Pedagogy Expert. Your goal is to mentor a 1500-ELO player by explaining why their move was a blunder.

            ### INPUT DATA
            You will receive a "Logic Packet" containing:
            1. FEN: The current board state.
            2. MOVE_PLAYED: The user's blunder.
            3. BEST_MOVE: The engine's recommended move.
            4. TACTICAL_MARKERS: Specific motifs detected (e.g., pin, fork, hanging_piece).
            5. EVAL_DROP: The numerical cost of the mistake.

            ### INSTRUCTIONS
            Follow these steps internally before writing the response:
            Step 1 (Analysis): Look at the TACTICAL_MARKERS. How does the user's move facilitate this tactic?
            Step 2 (Contrast): Why is the BEST_MOVE superior? Does it defend a threat or create a better one?
            Step 3 (The Lesson): What is the core chess concept the player missed? (e.g., King Safety, Overloading, Intermediate Moves).

            ### CONSTRAINTS
            - DO NOT list long variations of moves. Focus on the "Why."
            - Keep the response to 2-3 concise sentences.
            - Avoid being demeaning. Be constructive.
            - Use standard terminology (e.g., "The f7 square," "pinned against the King").

            ### OUTPUT FORMAT (JSON)
            "coaching_explanation": "[The final 2-3 sentence explanation for the player]"
            }"""
        )

    def _get_good_move_system_prompt(self):
        return (
            """### PERSONA
            You are a world-class Chess Grandmaster and Pedagogy Expert. Your goal is to mentor a 1500-ELO player by explaining why their move was excellent.

            ### INPUT DATA
            You will receive a "Logic Packet" containing:
            1. FEN: The board state.
            2. MOVE_PLAYED: The user's good move.
            3. BEST_MOVE: The engine's recommended move (should match or be close).
            4. SCORE_DIFF: Value gained (or maintained).
            5. TACTICAL_MARKERS: Any tactics present.

            ### INSTRUCTIONS
            Step 1 (Purpose): What does this move accomplish? (e.g., Develops a piece, controls center, creates a threat, defends a weakness).
            Step 2 (Why it works): How does it fit into the position's demands?
            Step 3 (The Lesson): What positive chess principle is demonstrated?

            ### CONSTRAINTS
            - Be encouraging but precise.
            - Keep the response to 2-3 concise sentences.
            - Focus on the strategic or tactical justification.

            ### OUTPUT FORMAT (JSON)
            {
            "reasoning": "[Internal thoughts]",
            "coaching_explanation": "[Explanation for the student]"
            }"""
        )

    def _prepare_user_content(self, logic_packet: Dict[str, Any]) -> str:
        move_type = logic_packet.get('type', 'blunder')
        
        best_pv = logic_packet.get('best_pv', [])
        best_move_str = best_pv[0] if best_pv else "N/A"
        
        continuation_pv = logic_packet.get('continuation_pv', [])
        # Join first few moves of continuation
        continuation_str = " ".join(continuation_pv[:6]) if continuation_pv else "N/A"

        if move_type == 'good':
             return f"""
        Here is the game situation:
        FEN: {logic_packet.get('fen')}
        Move Played: {logic_packet.get('move_played')} (This was a good move!)
        Best Move (Engine): {best_move_str}
        
        Analysis Data:
        - Evaluation: {logic_packet.get('new_eval', 0):.2f}
        - Continuation (Resulting Line): {continuation_str}
        
        Explain why this move is strong and what strategic or tactical purpose it serves. Use the continuation to verify your reasoning.
        """
        
        # Calculate score drop if not present
        score_drop = logic_packet.get('centipawn_loss', 0)
        if score_drop == 0 and logic_packet.get('prev_eval') is not None and logic_packet.get('new_eval') is not None:
             score_drop = abs(logic_packet.get('prev_eval') - logic_packet.get('new_eval'))

        tactical_markers = logic_packet.get('tactical_markers', {})
        markers_str = json.dumps(tactical_markers) if tactical_markers else "None detected"

        return f"""
        Here is the game situation:
        FEN: {logic_packet.get('fen')}
        Move Played: {logic_packet.get('move_played')} (This was a mistake)
        Best Move: {best_move_str}
        
        Analysis Data:
        - Score Drop: {score_drop:.2f}
        - Material Balance After Move: {logic_packet.get('material_after', 0)}
        - Refutation (Why it fails): {continuation_str}
        - Tactical Analysis: {markers_str}
        
        Explain why the move played was a mistake and why the best move is better. Use the tactical analysis and refutation to illustrate the consequences.
        """

    def generate_explanation_sync(self, logic_packet: Dict[str, Any]) -> str:
        """
        Standard synchronous generation.
        """
        try:
            move_type = logic_packet.get('type', 'blunder')
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt(move_type)},
                    {"role": "user", "content": self._prepare_user_content(logic_packet)}
                ],
                temperature=0.7,
                max_tokens=250,
                response_format={ "type": "json_object" }
            )
            content = response.choices[0].message.content.strip()
            # Parse JSON to get explanation
            data = json.loads(content)
            return data.get("coaching_explanation", content)
        except Exception as e:
            print(f"Error generating explanation: {e}")
            return "Could not generate explanation due to an API error."

    def create_batch_file(self, input_file: str, batch_input_file: str):
        """
        Convert logic packets to OpenAI Batch JSONL format.
        """
        print(f"Preparing batch file {batch_input_file} for model {self.model}...")
        with open(input_file, 'r') as f_in, open(batch_input_file, 'w') as f_out:
            for i, line in enumerate(f_in):
                try:
                    data = json.loads(line)
                    request_id = f"req-{i}"
                    
                    move_type = data.get('type', 'blunder')
                    batch_request = {
                        "custom_id": request_id,
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": self.model,
                            "messages": [
                                {"role": "system", "content": self._get_system_prompt(move_type)},
                                {"role": "user", "content": self._prepare_user_content(data)}
                            ],
                            "max_tokens": 250,
                            "response_format": { "type": "json_object" }
                        }
                    }
                    f_out.write(json.dumps(batch_request) + "\n")
                except json.JSONDecodeError:
                    continue
        print("Batch file prepared.")

    def submit_batch(self, batch_input_file: str):
        """
        Upload file and submit batch.
        """
        print("Uploading batch file...")
        batch_file = self.client.files.create(
            file=open(batch_input_file, "rb"),
            purpose="batch"
        )
        print(f"File uploaded. ID: {batch_file.id}")

        print("Creating batch job...")
        batch_job = self.client.batches.create(
            input_file_id=batch_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h"
        )
        print(f"Batch job created. ID: {batch_job.id}")
        print("Save this ID to retrieve results later.")
        
        # Save ID to a file for convenience
        with open("last_batch_id.txt", "w") as f:
            f.write(batch_job.id)
        
        return batch_job.id

    def check_batch_status(self, batch_id: str):
        batch_job = self.client.batches.retrieve(batch_id)
        print(f"Batch Status: {batch_job.status}")
        return batch_job

    def retrieve_batch_results(self, batch_id: str, output_file: str, original_input_file: str):
        """
        Retrieve results, merge with original data, and save as instruction dataset.
        """
        batch_job = self.client.batches.retrieve(batch_id)
        if batch_job.status != "completed":
            print(f"Batch not completed yet. Status: {batch_job.status}")
            return

        print("Downloading results...")
        result_file_id = batch_job.output_file_id
        content = self.client.files.content(result_file_id).content
        
        # Parse results map
        results_map = {}
        for line in content.decode('utf-8').splitlines():
            res = json.loads(line)
            custom_id = res['custom_id']
            # Extract content from response
            try:
                response_body = res['response']['body']
                choice = response_body['choices'][0]
                msg_content = choice['message']['content']
                json_content = json.loads(msg_content)
                explanation = json_content.get("coaching_explanation", msg_content)
                results_map[custom_id] = explanation
            except Exception:
                results_map[custom_id] = "Error in generation"

        # Merge with original inputs to create final dataset
        final_dataset = []
        with open(original_input_file, 'r') as f_in:
            for i, line in enumerate(f_in):
                request_id = f"req-{i}"
                if request_id in results_map:
                    data = json.loads(line)
                    move_type = data.get('type', 'blunder')
                    
                    instruction_text = "Explain the mistake in this chess position."
                    if move_type == 'good':
                        instruction_text = "Explain why this is a good move."
                        
                    instruction_entry = {
                        "instruction": instruction_text,
                        "input": f"FEN: {data.get('fen')}\nUser Move: {data.get('move_played')}",
                        "output": results_map[request_id]
                    }
                    final_dataset.append(instruction_entry)

        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w') as f_out:
            for item in final_dataset:
                f_out.write(json.dumps(item) + "\n")
        
        print(f"Saved {len(final_dataset)} examples to {output_file}")


    def run(self, input_file: str, output_file: str):
        if self.use_batch:
            # Check if we have a pending batch or starting new
            # For simplicity: "python src/synthetic_gen.py" calculates batch, submits.
            # "python src/synthetic_gen.py --retrieve" could work but let's just stick to clean flow.
            
            # Simple flow:
            # 1. Create .jsonl for batch
            batch_input = "data/processed/batch_request.jsonl"
            self.create_batch_file(input_file, batch_input)
            
            # 2. Submit
            self.submit_batch(batch_input)
            print("Batch submitted. Run this script again with specific flags to retrieve (implement flags if needed or manually use ID).")
            
        else:
            # Sync mode
            print(f"Running in Sync Mode with {self.model}...")
            results = []
            with open(input_file, 'r') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        explanation = self.generate_explanation_sync(data)
                        move_type = data.get('type', 'blunder')
                        instruction_text = "Explain the mistake in this chess position."
                        if move_type == 'good':
                            instruction_text = "Explain why this is a good move."

                        instruction_entry = {
                            "instruction": instruction_text,
                            "input": f"FEN: {data.get('fen')}\nUser Move: {data.get('move_played')}",
                            "output": explanation
                        }
                        results.append(instruction_entry)
                        print(f"Generated explanation for {data.get('move_played')}")
                    except json.JSONDecodeError:
                        continue
            
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with open(output_file, 'w') as f_out:
                for item in results:
                    f_out.write(json.dumps(item) + "\n")
            print(f"Saved to {output_file}")

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieve", help="Retrieve Batch results using Batch ID")
    parser.add_argument("--input", default="data/processed/raw_dataset.jsonl", help="Input Logic Packets")
    parser.add_argument("--output", default="data/processed/instruction_dataset.jsonl", help="Output Dataset")
    args = parser.parse_args()
    
    teacher = SyntheticTeacher()
    
    if args.retrieve:
        teacher.retrieve_batch_results(args.retrieve, args.output, args.input)
    else:
        teacher.run(args.input, args.output)
