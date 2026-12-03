
from pathlib import Path
import json

from docling.document_converter import DocumentConverter

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Create output directory if it doesn't exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def ingest_pdf(pdf_path: Path, converter: DocumentConverter):
    """
    Convert a PDF into a structured Docling document.

    Save:
    1. Markdown representation
    2. JSON representation
    """

    print(f"\nProcessing: {pdf_path.name}")

    try:
        # Step 1: Convert PDF
        result = converter.convert(source=pdf_path)

        # Step 2: Obtain structured document
        doc = result.document

        # Step 3: Export Markdown
        markdown_content = doc.export_to_markdown()

        markdown_path = PROCESSED_DIR / f"{pdf_path.stem}.md"

        markdown_path.write_text(
            markdown_content,
            encoding="utf-8"
        )

        # Step 4: Export structured JSON
        document_json = doc.export_to_dict()

        json_path = PROCESSED_DIR / f"{pdf_path.stem}.json"

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(
                document_json,
                file,
                indent=2,
                ensure_ascii=False
            )

        print(f"Successfully processed: {pdf_path.name}")
        print(f"Markdown saved: {markdown_path}")
        print(f"JSON saved: {json_path}")

        return {
            "document_name": pdf_path.name,
            "markdown_path": str(markdown_path),
            "json_path": str(json_path),
            "status": "success"
        }

    except Exception as error:

        print(f"Failed to process {pdf_path.name}")
        print(f"Error: {error}")

        return {
            "document_name": pdf_path.name,
            "status": "failed",
            "error": str(error)
        }

def ingest_all_documents():

    # Initialize converter once and reuse it
    converter = DocumentConverter()

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found in data/raw/")
        return

    results = []

    for pdf_path in pdf_files:

        result = ingest_pdf(pdf_path, converter)

        results.append(result)

    successful = sum(
        1 for result in results
        if result["status"] == "success"
    )

    print("\n========== INGESTION SUMMARY ==========")
    print(f"Total documents: {len(pdf_files)}")
    print(f"Successfully processed: {successful}")
    print(f"Failed: {len(pdf_files) - successful}")
    print("=======================================")

if __name__ == "__main__":
    ingest_all_documents()