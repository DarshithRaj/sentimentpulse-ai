# 📈 SentimentPulse AI — Multi-Lingual Customer Routing Engine

SentimentPulse AI is a production-grade NLP operational control center designed to automate customer support ticket workflows. By feeding unstructured, multi-lingual customer reviews through a local transformer architecture, the system translates text into high-dimensional semantic embeddings, computes probability logits, and instantly routes urgent tickets to high-priority operational queues.

## 🔗 Live Deployment
You can interact with the live operational control center here: [SentimentPulse AI Live Dashboard](https://sentimentpulse-ai.streamlit.app/)

---

## 🚀 Core Technical Architecture

The platform architecture is split into decoupled layers to ensure lightweight execution and highly maintainable components:

1. **Linguistic Embedding Core (`core/tokenizer_engine.py`):** Utilizes `AutoTokenizer` to ingest raw text and map words to their precise vocabulary indices. Implements dynamic padding and attention masking to generate uniform tensor matrices ($1 \times 16$ input sequence mapping) for deep learning consumption.
2. **Neural Inference Engine (`core/model_inference.py`):** Configures a sequence classification head over a `distilbert-base-uncased` transformer backbone. The engine maps textual representations into raw logit vectors, applying a mathematical **Softmax** activation layer to derive probability weights for routing categories.
3. **Operations Control Center (`app.py`):** A frontend analytical dashboard built using Streamlit that enables both asynchronous individual ticket testing and automated batch processing operations.

---

## 🛠️ Performance Optimizations for Inference

To ensure enterprise-level throughput during local inference, the engine incorporates specific production constraints:
* **Gradient Deactivation (`torch.no_grad()`):** Disables PyTorch's autograd engine during forward-pass inference. This prevents the tracking of gradient histories, cuts memory footprint by over 50%, and significantly decreases processing latency.
* **Evaluation Mode Configuration (`self.model.eval()`):** Explicitly freezes internal model parameters—deactivating dropout layers and stabilizing batch normalization bounds—guaranteeing deterministic, reproducible classification outputs.
* **Edge-Case Resilience:** The tokenization layer is explicitly built to process context clues across colloquial phrasing and mixed-language configurations (e.g., Hinglish), avoiding keyword-matching data silos.

---

## 🚦 Getting Started & Local Deployment

### 1. Clone & Initialize the Workspace Directory
```bash
git clone [https://github.com/DarshithRaj/sentimentpulse-ai.git](https://github.com/DarshithRaj/sentimentpulse-ai.git)
cd sentimentpulse-ai

python -m pip install -r requirements.txt
streamlit run app.py
