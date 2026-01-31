import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

# We found that 'facebook/bart-large-cnn' is reliable on the free tier.
# It is a 400M parameter model, fitting the "Small Language Model" requirement.
REPO_ID = "facebook/bart-large-cnn"

def query_hf_inference(prompt: str, max_new_tokens: int = 500, temperature: float = 0.3) -> str:
    """
    Calls Hugging Face Inference API.
    Supports both Summarization models and Chat/Instruct models.
    """
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable is not set")

    client = InferenceClient(token=hf_token)
    
    try:
        # Check if we are using a dedicated summarization model
        if "bart" in REPO_ID or "pegasus" in REPO_ID:
            # For BART/Pegasus, the 'prompt' is the text to summarize.
            # We strip the instruction part if it exists to just get the text.
            # (The prompt template adds "Summarize the following...", we might need to be careful).
            
            # Simple heuristic: if the prompt is very long or structured, just pass it.
            # But BART expects just the article.
            # Let's clean the prompt roughly if it contains the template.
            clean_text = prompt.replace("Summarize the following text efficiently.\nFocus on key points and avoid unnecessary details.\nUse bullet points for the summary.\n\nText:\n", "")
            clean_text = clean_text.replace("\n\nSummary:", "")
            
            # Using default parameters as max_length/temperature seem to be problematic in this client version
            response = client.summarization(
                clean_text,
                model=REPO_ID
            )
            # Response is typically a list of dicts in raw API, or an object in InferenceClient
            # client.summarization returns a single Summary object or list?
            # It usually returns a generic object with `summary_text`.
            
            return response.summary_text

        else:
            # Fallback for Instruct/Chat models (Phi-3, Qwen, etc.)
            messages = [
                {"role": "user", "content": prompt}
            ]
            
            response = client.chat_completion(
                messages=messages,
                model=REPO_ID,
                max_tokens=max_new_tokens,
                temperature=temperature
            )
            
            return response.choices[0].message.content

    except Exception as e:
        # Improve error message
        raise ConnectionError(f"HF Inference API Error: {str(e)}")

