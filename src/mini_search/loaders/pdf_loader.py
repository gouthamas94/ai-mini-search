import pdfplumber

def extract_pdf_text(pdf_path: str) -> str:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            txt = txt.replace("\r\n", "\n").replace("\r", "\n")
            pages.append(txt)
    return "\n".join(pages)