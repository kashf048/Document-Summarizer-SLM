import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# Explicitly load .env from parent directory
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '..', '.env'))

token = os.getenv("HF_TOKEN")
print(f"Token loaded: {'Yes' if token else 'No'} (First 4 chars: {token[:4] if token else 'None'})")

if not token:
    print("ERROR: HF_TOKEN is missing.")
    exit(1)

client = InferenceClient(token=token)

models_to_test = [
    "microsoft/Phi-3-mini-4k-instruct",
    "microsoft/Phi-3.5-mini-instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "google/gemma-2-2b-it",
    "HuggingFaceH4/zephyr-7b-beta",
    "facebook/bart-large-cnn" # Summarization task model
]

print("\nStarting Connectivity Test...\n")

for model in models_to_test:
    print(f"Testing model: {model}")
    try:
        if "bart" in model:
            # BART is a summarization model, use summarization endpoint
            print("  -> Using summaries endpoint")
            response = client.summarization("This is a test sentence being summarized.", model=model)
            print(f"  -> SUCCESS: {str(response)[:50]}...")
        else:
            # Others are chat models
            print("  -> Using chat_completion endpoint")
            response = client.chat_completion(
                messages=[{"role": "user", "content": "Say hello."}],
                model=model,
                max_tokens=20
            )
            print(f"  -> SUCCESS: {response.choices[0].message.content}")
            
    except Exception as e:
        print(f"  -> FAILED: {str(e)}")
    print("-" * 30)
