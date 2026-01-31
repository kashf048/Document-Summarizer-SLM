from langchain_text_splitters import RecursiveCharacterTextSplitter
from ..services.hf_inference import query_hf_inference
import os

# Load prompt template
PROMPT_PATH = os.path.join(os.path.dirname(__file__), '../../prompts/summarization_prompt.txt')

def load_prompt_template():
    if os.path.exists(PROMPT_PATH):
        with open(PROMPT_PATH, 'r') as f:
            return f.read()
    return "Summarize the following:\n{text}"

def summarize_document(text: str, summary_type: str = "short") -> str:
    """
    Orchestrates the summarization process:
    1. Splits text into chunks.
    2. Summarizes each chunk using HF Inference.
    3. Combines summaries.
    """
    
    # 1. Split Text
    # Phi-3 context is 4k. Safely chunking to ~1000-1500 chars to leave room for prompt + output.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    
    prompt_template = load_prompt_template()
    if summary_type == "detailed":
        # Modify prompt slightly for detailed? 
        # For now, just keeping it simple as requested, maybe just more tokens?
        # Or appending instruction.
        pass

    chunk_summaries = []
    
    # 2. Summarize Each Chunk
    for i, chunk in enumerate(chunks):
        # Format prompt
        formatted_prompt = prompt_template.format(text=chunk)
        if summary_type == "detailed":
            formatted_prompt += "\nProvide more details."
            
        try:
            summary = query_hf_inference(formatted_prompt)
            chunk_summaries.append(summary)
        except Exception as e:
            chunk_summaries.append(f"[Error summarizing chunk {i+1}: {str(e)}]")

    # 3. Combine
    final_summary = "\n\n".join(chunk_summaries)
    
    # Optional: If there are many chunks, we could summarize the summary.
    # But user asked for "Chunk summaries are combined into a final summary". 
    # Taking that literally for simplicity and speed (Model extraction).
    
    return final_summary
