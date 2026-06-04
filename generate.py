import torch
from transformers import pipeline
import argparse

def generate_text(model_path, prompt, max_length=50, decoding_strategy="greedy", num_beams=5, top_p=0.92):
    print(f"Generating text from {model_path} with prompt: '{prompt}' using {decoding_strategy} search")

    generator = pipeline('text-generation', model=model_path, tokenizer=model_path)

    gen_kwargs = {"max_length": max_length, "num_return_sequences": 1}

    if decoding_strategy == "beam":
        gen_kwargs.update({
            "num_beams": num_beams,
            "no_repeat_ngram_size": 2,
            "early_stopping": True,
        })
    elif decoding_strategy == "nucleus":
        gen_kwargs.update({
            "do_sample": True,
            "top_p": top_p,
            "top_k": 0,
        })
    
    results = generator(prompt, **gen_kwargs)

    return results[0]['generated_text']

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="The future of AI is")
    parser.add_argument("--strategy", type=str, default="greedy", choices=["greedy", "beam", "nucleus"])
    args = parser.parse_args()

    model_path = "./fine_tuned_gpt2"
    generated = generate_text(model_path, args.prompt, decoding_strategy=args.strategy)
    print("\nGenerated Text:")
    print("-" * 20)
    print(generated)
    print("-" * 20)
