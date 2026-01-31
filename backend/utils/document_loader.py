import io
from pypdf import PdfReader
from docx import Document

def load_document(file_content: bytes, filename: str) -> str:
    """
    Extract text from uploaded file based on extension.
    Supported extensions: .txt, .pdf, .docx
    """
    ext = filename.split('.')[-1].lower()
    
    if ext == 'txt':
        return file_content.decode('utf-8')
    
    elif ext == 'pdf':
        try:
            pdf_reader = PdfReader(io.BytesIO(file_content))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            raise ValueError(f"Error reading PDF: {str(e)}")
            
    elif ext == 'docx':
        try:
            doc = Document(io.BytesIO(file_content))
            text = "\n".join([para.text for para in doc.paragraphs])
            return text
        except Exception as e:
            raise ValueError(f"Error reading DOCX: {str(e)}")
            
    else:
        raise ValueError(f"Unsupported file format: {ext}")
