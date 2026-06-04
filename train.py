import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, TextDataset, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments, pipeline

def train_model(train_file, model_name='gpt2', output_dir='./results', epochs=3):
    print(f"Loading {model_name} tokenizer and model...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    # Set pad token to eos token because GPT2 does not have a pad token
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading dataset from {train_file}...")
    train_dataset = TextDataset(
        tokenizer=tokenizer,
        file_path=train_file,
        block_size=128
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    print("Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        save_steps=100,
        save_total_limit=2,
        logging_dir='./logs',
        logging_steps=10,
        report_to="none" # Disable wandb/tensorboard for simplicity
    )

    print("Initializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving model to {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Training completed!")

def generate_text(model_path, prompt, max_length=50):
    print(f"Generating text from {model_path} with prompt: '{prompt}'")
    generator = pipeline('text-generation', model=model_path, tokenizer=model_path)
    results = generator(prompt, max_length=max_length, num_return_sequences=1)
    return results[0]['generated_text']

if __name__ == "__main__":
    train_file = "custom_data.txt"
    output_dir = "./fine_tuned_gpt2"
    
    # Train the model
    train_model(train_file, output_dir=output_dir, epochs=5)
    
    # Test generation
    prompt = "Artificial Intelligence is"
    generated = generate_text(output_dir, prompt)
    print("\nGenerated Text:")
    print("-" * 20)
    print(generated)
    print("-" * 20)
