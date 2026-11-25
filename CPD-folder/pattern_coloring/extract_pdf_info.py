#!/usr/bin/env python3
"""
Script to extract text from PDF and understand the experiment methodology
"""
import sys
try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

def extract_pdf_text(pdf_path):
    """Extract text from PDF using available library"""
    text = ""
    
    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            print(f"pdfplumber failed: {e}")
    
    if HAS_PYPDF2:
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            print(f"PyPDF2 failed: {e}")
    
    return None

if __name__ == "__main__":
    pdf_path = "patternColoring.pdf"
    text = extract_pdf_text(pdf_path)
    
    if text:
        print("=" * 80)
        print("EXTRACTED PDF TEXT:")
        print("=" * 80)
        print(text[:5000])  # Print first 5000 chars
        if len(text) > 5000:
            print(f"\n... (total {len(text)} characters)")
    else:
        print("Could not extract text. Please install: pip install pdfplumber or pip install PyPDF2")

