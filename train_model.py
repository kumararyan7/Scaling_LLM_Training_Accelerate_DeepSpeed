from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from utils_dataset import load_and_tokenize_dataset

def main():
    model_name = "distilgpt2"
    dataset, tokenizer = load_and_tokenize_dataset(model_name)

    #load model 
    model = AutoModelForCausalLM.from_pretrained(model_name)

    #define training args
    args = TrainingArguments(
        output_dir ="./scaled_model",
        peer_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=2,
        fp16 =True,
        evaluation_strategy="no",
        logging_steps =10,
        save_total_limit=1,
        deepspeed="ds_config.json",
        report_to ="none",
    )

    trainer = Trainer(
        model= model,
        args = args,
        train_dataset=dataset,
    )

    print("\n Starting Multi GPU Training with accelerate + Deepspeed..\n")
    trainer.train()
    print("\n✅ Training Complete. Model saved in './scaled_model'.\n")

if __name__ == "__main__":
    main()