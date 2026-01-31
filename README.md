# Document Summarization System

A lightweight, database-free document summarization tool using Small Language Models (SLMs) via Hugging Face Inference API.

## Features
- **Frontend**: Streamlit (Web UI)
- **Backend**: FastAPI
- **Model**: Phi-3 Mini (via Hugging Face API)
- **Supported Formats**: PDF, DOCX, TXT
- **No Database**: Purely in-memory processing

## Prerequisites
- Python 3.9+
- Hugging Face API Token

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Configuration**
   Create a `.env` file in the `document_summarizer` directory (or set env vars manually):
   ```
   HF_TOKEN=your_hugging_face_token_here
   ```

## Running the System

### 1. Start Backend
Navigate to `document_summarizer` root:
```bash
uvicorn backend.main:app --reload
```
API will be running at `http://localhost:8000`.

### 2. Start Frontend
Open a new terminal, navigate to `document_summarizer` root:
```bash
streamlit run frontend/streamlit_app.py
```
Wrapper UI will open in your browser (usually `http://localhost:8501`).

## Usage
1. Open the Streamlit App.
2. Upload a document.
3. Select "Short" or "Detailed" summary.
4. Click "Generate Summary".
