from datasets import load_dataset
from transformers import AutoTokenizer

def load_and_tokenize_dataset(model_name:str,max_length: int =128):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = load_dataset ("imdb", split= "train[:1%]")

    def tokenize(batch):
        return tokenizer(batch["text"],truncation = True,padding = "max_length",max_length = max_length)
    
    dataset = dataset.map(tokenize,batched = True)
    dataset.set_format("torch")
    return dataset , tokenizer

    
