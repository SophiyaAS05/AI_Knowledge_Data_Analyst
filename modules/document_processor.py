import io
import fitz
import pdfplumber
import os
import re
import json
import pandas as pd
try:
    from docx import Document
    DOCX_AVAILABLE = True
except Exception:
    DOCX_AVAILABLE = False

try:
    from pptx import Presentation
    PPTX_AVAILABLE = True
except Exception:
    PPTX_AVAILABLE = False

def extract_text_from_pdf(path_or_bytes):
    # Try PyMuPDF first
    try:
        if hasattr(path_or_bytes, 'read'):
            data = path_or_bytes.getvalue() if hasattr(path_or_bytes, 'getvalue') else path_or_bytes.read()
            doc = fitz.open(stream=data, filetype='pdf')
        else:
            doc = fitz.open(path_or_bytes)
        text = []
        for page in doc:
            text.append(page.get_text())
        return "\n".join(text)
    except Exception:
        # Fallback to pdfplumber
        try:
            if hasattr(path_or_bytes, 'read'):
                f = io.BytesIO(path_or_bytes.getvalue() if hasattr(path_or_bytes, 'getvalue') else path_or_bytes.read())
            else:
                f = path_or_bytes
            text = []
            with pdfplumber.open(f) as pdf:
                for page in pdf.pages:
                    text.append(page.extract_text() or "")
            return "\n".join(text)
        except Exception:
            return ""

def extract_text_from_docx(path_or_buffer):
    """Extract text from Word document"""
    if not DOCX_AVAILABLE:
        return ""
    try:
        if hasattr(path_or_buffer, 'read'):
            f = io.BytesIO(path_or_buffer.getvalue() if hasattr(path_or_buffer, 'getvalue') else path_or_buffer.read())
        else:
            f = path_or_buffer
        doc = Document(f)
        text = []
        for para in doc.paragraphs:
            text.append(para.text)
        return "\n".join(text)
    except Exception as e:
        return f"Error extracting DOCX: {str(e)}"

def extract_text_from_pptx(path_or_buffer):
    """Extract text from PowerPoint presentation"""
    if not PPTX_AVAILABLE:
        return ""
    try:
        if hasattr(path_or_buffer, 'read'):
            f = io.BytesIO(path_or_buffer.getvalue() if hasattr(path_or_buffer, 'getvalue') else path_or_buffer.read())
        else:
            f = path_or_buffer
        prs = Presentation(f)
        text = []
        for slide_idx, slide in enumerate(prs.slides, 1):
            text.append(f"--- Slide {slide_idx} ---")
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    if shape.text.strip():
                        text.append(shape.text)
        return "\n".join(text)
    except Exception as e:
        return f"Error extracting PPTX: {str(e)}"

def extract_text_from_excel(path_or_buffer):
    """Extract text from Excel files"""
    try:
        if hasattr(path_or_buffer, 'read'):
            f = io.BytesIO(path_or_buffer.getvalue() if hasattr(path_or_buffer, 'getvalue') else path_or_buffer.read())
        else:
            f = path_or_buffer
        excel_file = pd.ExcelFile(f)
        text = []
        for sheet in excel_file.sheet_names:
            df = pd.read_excel(f, sheet_name=sheet)
            text.append(f"--- Sheet: {sheet} ---")
            text.append(df.to_string())
        return "\n".join(text)
    except Exception as e:
        return f"Error extracting Excel: {str(e)}"

def extract_text_from_json(path_or_buffer):
    """Extract text from JSON files"""
    try:
        if hasattr(path_or_buffer, 'read'):
            content = path_or_buffer.read().decode('utf-8', errors='ignore')
        else:
            with open(path_or_buffer, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        data = json.loads(content)
        return json.dumps(data, indent=2)
    except Exception as e:
        return f"Error extracting JSON: {str(e)}"

def read_txt(path_or_buffer):
    if hasattr(path_or_buffer, 'read'):
        return path_or_buffer.read().decode('utf-8', errors='ignore')
    else:
        with open(path_or_buffer, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()

def clean_text(text: str):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def chunk_text(text: str, chunk_size=500, overlap=50):
    tokens = text.split()
    if not tokens:
        return []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size - 1)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end])
        chunks.append(chunk)
        if end >= len(tokens):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def get_document_summary(text: str, file_type: str = "document"):
    """Generate summary stats about a document"""
    words = len(text.split())
    chars = len(text)
    lines = len(text.split('\n'))
    return {
        "file_type": file_type,
        "word_count": words,
        "character_count": chars,
        "line_count": lines,
        "preview": text[:300] + "..." if len(text) > 300 else text
    }

def clean_text(text: str):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def chunk_text(text: str, chunk_size=500, overlap=50):
    tokens = text.split()
    if not tokens:
        return []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size - 1)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end])
        chunks.append(chunk)
        if end >= len(tokens):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks
