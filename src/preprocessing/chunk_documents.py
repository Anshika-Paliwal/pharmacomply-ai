
import json
from pathlib import Path

from docling_core.types.doc.document import DoclingDocument
from docling.chunking import HybridChunker


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNK_DIR = PROCESSED_DIR / "chunks"

CHUNK_DIR.mkdir(parents=True, exist_ok=True)


def chunk_document(json_path: Path, chunker: HybridChunker):

    print(f"\nProcessing: {json_path.name}")

    # 1. Load the previously extracted JSON
    with json_path.open("r", encoding="utf-8") as file:
        document_data = json.load(file)

    # 2. Reconstruct the structured DoclingDocument
    document = DoclingDocument.model_validate(document_data)

    # 3. Generate structure-aware chunks
    chunks = list(chunker.chunk(dl_doc=document))

    output_path = CHUNK_DIR / f"{json_path.stem}_chunks.jsonl"

    # 4. Save chunks with metadata
    with output_path.open("w", encoding="utf-8") as output_file:

        for index, chunk in enumerate(chunks):

            contextualized_text = chunker.contextualize(
                chunk=chunk
            )

            metadata = chunk.meta.model_dump(mode="json")

            record = {
                "chunk_id": f"{json_path.stem}_{index}",
                "document_name": json_path.stem,
                "chunk_index": index,
                "text": chunk.text,
                "contextualized_text": contextualized_text,
                "metadata": metadata
            }

            output_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"Total chunks: {len(chunks)}")
    print(f"Saved to: {output_path}")

    return len(chunks)


def main():

    # One chunker instance shared across documents
    chunker = HybridChunker()

    json_files = sorted(PROCESSED_DIR.glob("*.json"))

    if not json_files:
        print("No processed JSON documents found.")
        return

    total_chunks = 0

    for json_path in json_files:
        total_chunks += chunk_document(json_path, chunker)

    print("\n========== CHUNKING SUMMARY ==========")
    print(f"Documents processed: {len(json_files)}")
    print(f"Total chunks generated: {total_chunks}")
    print("======================================")


if __name__ == "__main__":
    main()
