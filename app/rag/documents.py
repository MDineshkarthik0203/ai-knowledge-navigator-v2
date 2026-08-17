from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
def load_pdf(file_path):
    path=Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found: {file_path}"
        )
    if path.suffix.lower()!=".pdf":
        raise ValueError(
            "The provided file must be in a PDF format"
        )
    loader=PyPDFLoader(str(path))
    documents=loader.load()
    return documents