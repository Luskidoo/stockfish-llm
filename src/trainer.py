from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

class StockfishTrainer:
    def __init__(self, model_name="unsloth/llama-3-8b-instruct-bnb-4bit"):
        self.max_seq_length = 2048
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=self.max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj",],
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing=True,
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
        )

    def train(self, dataset_path, output_dir="outputs"):
        """
        Train the model on the given dataset.
        Dataset expected to be standard jsonl or similar format compat with datasets library.
        """
        dataset = load_dataset("json", data_files=dataset_path, split="train")
        
        # Format dataset: expect "instruction", "input", "output" or similar
        # For this project: 
        # Input: [FEN] + [User Move] + [Stockfish Best Move] + [Logic Packet]
        # Response: [Coaching Explanation]
        # mapping to alpaca format
        
        def formatting_prompts_func(examples):
            instructions = examples["instruction"]
            inputs = examples["input"]
            outputs = examples["output"]
            texts = []
            for instruction, input, output in zip(instructions, inputs, outputs):
                text = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""
                texts.append(text + self.tokenizer.eos_token)
            return { "text" : texts, }

        dataset = dataset.map(formatting_prompts_func, batched=True)

        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=self.max_seq_length,
            dataset_num_proc=2,
            packing=False,
            args=TrainingArguments(
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                warmup_steps=5,
                max_steps=60, # Small step count for demo
                learning_rate=2e-4,
                fp16=not torch.cuda.is_bf16_supported(),
                bf16=torch.cuda.is_bf16_supported(),
                logging_steps=1,
                optim="adamw_8bit",
                weight_decay=0.01,
                lr_scheduler_type="linear",
                seed=3407,
                output_dir=output_dir,
            ),
        )
        
        trainer.train()
        self.model.save_pretrained(f"{output_dir}/lora_model")

if __name__ == "__main__":
    # Example usage for local testing
    # trainer = StockfishTrainer()
    # trainer.train("data/processed/dataset.jsonl")
    pass
