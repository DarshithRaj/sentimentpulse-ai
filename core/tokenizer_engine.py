from transformers import AutoTokenizer

class SentimentTokenizer:
    def __init__(self, model_name="distilbert-base-uncased"):
        print(f"📦 Fetching local tokenizer core: {model_name}...")
        # AutoTokenizer automatically finds the best stable mirror to download from
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def process_text(self, raw_text: str):
        tokens = self.tokenizer.tokenize(raw_text)
        encoded_inputs = self.tokenizer(
            raw_text,
            padding='max_length',
            truncation=True,
            max_length=16,
            return_tensors="pt"
        )
        return {
            "raw_tokens": tokens,
            "input_ids": encoded_inputs["input_ids"][0].tolist(),
            "attention_mask": encoded_inputs["attention_mask"][0].tolist()
        }