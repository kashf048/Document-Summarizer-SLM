from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .utils.document_loader import load_document
from .summarization.chain import summarize_document
import uvicorn
import os

app = FastAPI(title="Document Summarizer API")

# Enable CORS for Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    # Check if API token is set
    # In a real app we might validate it here
    if not os.getenv("HF_TOKEN"):
        print("WARNING: HF_TOKEN not found in environment variables.")

@app.get("/")
def read_root():
    return {"message": "Document Summarizer Backend is running"}

@app.post("/summarize")
async def summarize_endpoint(
    file: UploadFile = File(...),
    summary_type: str = Form("short") # short or detailed
):
    try:
        # Load File
        content = await file.read()
        text = load_document(content, file.filename)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="Document appears to be empty or unreadable.")

        # Summarize
        summary = summarize_document(text, summary_type)
        
        return {"summary": summary}
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
