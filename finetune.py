import torch
import argparse
from unsloth import FastLanguageModel

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", 
                        type=str,
                        required=True,
                        help="Path to dataset file")
    parser.add_argument("--output_path", 
                        type=str, 
                        default="./kemcho-gemma",
                        help="Directory to save the fine-tuned model")
    parser.add_argument("--epochs", 
                        type=int, 
                        default=2,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", 
                        type=int, 
                        default=8,
                        help="Training batch size per device")
    return parser.parse_args()

def load_model():
    """Load Gemma model and set up LoRA"""
    print("Loading Gemma-7B model")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="google/gemma-7b",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=False,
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

def main():
    args = parse_args()
    
    print(f"Starting Gujarati fine-tuning")
    print(f"Data: {args.data_path}")
    print(f"Output: {args.output_path}")
    
    model, tokenizer = load_model()
    print("Model loaded successfully!")

if __name__ == "__main__":
    main()