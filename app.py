import streamlit as strl
import pandas as pd
from core.model_inference import SentimentInferenceEngine
import os

# Initialize Page Meta Configurations
strl.set_page_config(page_title="SentimentPulse AI", page_icon="📈", layout="wide")

@strl.cache_resource
def load_neural_core():
    """Caches the BERT model parameters so it only loads once into memory."""
    return SentimentInferenceEngine()

# Initialize AI Engine
engine = load_neural_core()

strl.title("📈 SentimentPulse AI — Multi-Lingual Customer Routing Engine")
strl.subheader("Enterprise Operations Control Center")
strl.markdown("---")

# Layout Split: Left for Single Text Processing, Right for Batch Operations
left_col, right_col = strl.columns(2)

with left_col:
    strl.header("📥 Live Ticket Ingestion")
    user_input = strl.text_area(
        "Enter live customer review or support log text:",
        placeholder="Type customer comments here..."
    )
    
    if strl.button("Process & Route Ticket", type="primary"):
        if user_input.strip() != "":
            with strl.spinner("Analyzing linguistic embeddings..."):
                results = engine.predict_routing(user_input)
                
            strl.success("Analysis Complete!")
            
            # Display Metrics Matrix
            strl.metric(label="Assigned Processing Queue", value=results["assigned_route"])
            strl.metric(label="Classification Confidence", value=f"{results['confidence_score']}%")
            
            # Probability Breakdown Table
            strl.markdown("### 📊 Neural Class Distributions")
            prob_df = pd.DataFrame(list(results["raw_probabilities"].items()), columns=["Queue Class", "Probability Weight"])
            strl.table(prob_df)
        else:
            strl.warning("Please insert valid text to analyze.")

with right_col:
    strl.header("📁 Bulk Batch Processing")
    mock_data_path = os.path.join("data", "mock_reviews.csv")
    
    if os.path.exists(mock_data_path):
        strl.info("Detected local workspace stream data: `data/mock_reviews.csv`")
        df = pd.read_csv(mock_data_path)
        
        if strl.button("Execute Stream Batch Run"):
            with strl.spinner("Running bulk inference pipeline..."):
                batch_routes = []
                batch_confidences = []
                
                for index, row in df.iterrows():
                    res = engine.predict_routing(strl.session_state.get(f"text_{index}", row["review_text"]))
                    batch_routes.append(res["assigned_route"])
                    batch_confidences.append(f"{res['confidence_score']}%")
                
                df["AI_Assigned_Route"] = batch_routes
                df["AI_Confidence"] = batch_confidences
                
            strl.success("Batch Ingestion Matrix Completed Successfully!")
            strl.dataframe(df, use_container_width=True)
    else:
        strl.error("Error: Local database batch stream `data/mock_reviews.csv` not found.")