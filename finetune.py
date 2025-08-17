import json
import torch
import argparse
import pandas as pd
from trl import SFTTrainer
from datasets import Dataset
from unsloth import FastLanguageModel
from transformers import TrainingArguments, EarlyStoppingCallback


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path", 
        type=str,
        required=True,
        help="Path to dataset file"
    )
    parser.add_argument(
        "--output_path", 
        type=str, 
        default="./kemcho-gemma",
        help="Directory to save the fine-tuned model"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=2,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=16,
        help="Training batch size per device"
    )
    parser.add_argument(
        "--validation_split", 
        type=float, 
        default=0.1,
        help="Fraction of data for validation"
    )
    parser.add_argument(
        "--use_4bit", 
        action="store_true",
        help="Use 4-bit quantization"
    )
    parser.add_argument(
        "--model_size", 
        choices=["2b", "7b"], 
        default="7b",
        help="Gemma model size to use"
    )
    return parser.parse_args()


def load_model(model_size="7b", use_4bit=False):
    """Load Gemma model and set up LoRA"""
    model_name = f"google/gemma-{model_size}"
    print(f"Loading {model_name} model")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=use_4bit,
    )
    
    print("Setting up LoRA")
    model = FastLanguageModel.get_peft_model(
        model,
        r=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_alpha=128,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing=True,
    )
    
    return model, tokenizer


def load_dataset(data_path):
    """Load Gujarati dataset from JSON file"""
    print(f"Loading dataset from {data_path}")
    
    with open(data_path, 'r', encoding='utf-8') as file:
        data = list()
        for line in file:
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    
    print(f"Loaded {len(data)} samples")
    return Dataset.from_pandas(pd.DataFrame(data))


def split_dataset(dataset, validation_split):
    """Split dataset into train and validation sets"""
    dataset = dataset.shuffle(seed=42)
    val_size = int(len(dataset) * validation_split)
    
    train_dataset = dataset.select(range(val_size, len(dataset)))
    val_dataset = dataset.select(range(val_size))
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    return train_dataset, val_dataset


def format_prompts(examples, tokenizer):
    """Format examples using Alpaca prompt template"""
    instructions = examples["instruction"]
    inputs = examples["input"] 
    outputs = examples["output"]
    
    texts = []
    for instruction, input_text, output in zip(instructions, inputs, outputs):
        if input_text is None:
            input_text = ""
        
        prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}{tokenizer.eos_token}"""
        texts.append(prompt)
    
    return {"text": texts}


def main():
    args = parse_args()
    
    print(f"Starting Gujarati fine-tuning...")
    print(f"Data: {args.data_path}")
    print(f"Output: {args.output_path}")
    
    model, tokenizer = load_model(args.model_size, args.use_4bit)
    
    dataset = load_dataset(args.data_path)
    dataset = dataset.map(
        lambda examples: format_prompts(examples, tokenizer),
        batched=True
    )
    
    # Split into train and validation
    train_dataset, val_dataset = split_dataset(dataset, args.validation_split)
    
    # Set up training with validation monitoring
    training_args = TrainingArguments(
        output_dir=args.output_path,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        logging_steps=25,
        eval_steps=100,
        learning_rate=2e-4,
        weight_decay=0.001,
        bf16=True,
        max_grad_norm=1.0,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        evaluation_strategy="steps",
        save_strategy="steps",
        save_steps=500,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=2048,
        packing=True,
        args=training_args,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Saving model...")
    model.save_pretrained(args.output_path)
    tokenizer.save_pretrained(args.output_path)
    print("Training completed!")


if __name__ == "__main__":
    main()
