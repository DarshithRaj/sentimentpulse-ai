import torch
from transformers import AutoModelForSequenceClassification
from core.tokenizer_engine import SentimentTokenizer
import torch.nn.functional as F

class SentimentInferenceEngine:
    def __init__(self, model_name="distilbert-base-uncased"):
        print(f"🧠 Loading local Neural Core: {model_name}...")
        # AutoModel handles network streams much better and downloads much faster
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        self.tokenizer_engine = SentimentTokenizer(model_name)
        self.model.eval()
        self.label_mapping = {0: "Urgent Support Needed", 1: "Standard Query / Positive"}

    def predict_routing(self, raw_text: str):
        processed_data = self.tokenizer_engine.process_text(raw_text)
        input_ids = torch.tensor([processed_data["input_ids"]])
        attention_mask = torch.tensor([processed_data["attention_mask"]])

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            
        logits = outputs.logits
        probabilities = F.softmax(logits, dim=1).flatten().tolist()
        prediction_index = torch.argmax(logits, dim=1).item()
        
        return {
            "text": raw_text,
            "assigned_route": self.label_mapping[prediction_index],
            "confidence_score": round(probabilities[prediction_index] * 100, 2),
            "raw_probabilities": {
                "Urgent/Negative": round(probabilities[0] * 100, 2),
                "Standard/Positive": round(probabilities[1] * 100, 2)
            }
        }