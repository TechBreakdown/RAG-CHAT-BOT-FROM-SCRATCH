"""PDF validation and page-by-page text extraction using PyPDF."""

from io import BytesIO
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFProcessingError(Exception):
    """Raised when an uploaded PDF cannot be parsed or contains no text."""


def extract_pdf_pages(file_bytes: bytes, filename: str) -> tuple[list[dict], int]:
    """Extract non-empty text pages and metadata from PDF bytes.

    Returns:
        A tuple of (pages, total_page_count) where each page item is:
        {"text": str, "metadata": {"source": filename, "page": int}}.
    """
    if not file_bytes:
        raise PDFProcessingError("The uploaded file is empty.")

    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError("Invalid file type. Please upload a .pdf file.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFProcessingError(
            "Could not read this PDF—it appears corrupted or malformed."
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(f"Failed to open PDF: {exc}") from exc

    if reader.is_encrypted:
        raise PDFProcessingError(
            "This PDF is password-protected. Please unlock it before uploading."
        )

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise PDFProcessingError("This PDF contains zero pages.")

    extracted_pages: list[dict] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned_text = "\n".join(
            line.strip() for line in raw_text.splitlines() if line.strip()
        )
        if cleaned_text:
            extracted_pages.append(
                {
                    "text": cleaned_text,
                    "metadata": {
                        "source": filename,
                        "page": page_idx,
                    },
                }
            )

    if not extracted_pages:
        raise PDFProcessingError(
            "No selectable text was found in this PDF (it may contain scanned images only)."
        )

    return extracted_pages, total_pages
