"""Export curated in-catalog Goodreads books to a clean CSV file.

    python export_catalog.py
"""
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "data" / "books.jsonl"
OUTPUT_PATH = BASE_DIR / "data" / "catalog_clean.csv"


def export_clean_catalog(input_path: Path = INPUT_PATH, output_path: Path = OUTPUT_PATH) -> int:
    """Read books.jsonl and export in-catalog rows to catalog_clean.csv."""
    rows_written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        input_path.open("r", encoding="utf-8") as fin,
        output_path.open("w", encoding="utf-8", newline="") as fout,
    ):
        writer = csv.DictWriter(
            fout,
            fieldnames=["book_id", "title", "description", "clean_tropes", "n_ratings"],
        )
        writer.writeheader()
        for line in fin:
            book = json.loads(line)
            if not book.get("in_catalog"):
                continue
            writer.writerow(
                {
                    "book_id": book["id"],
                    "title": book["title"],
                    "description": book["description"],
                    "clean_tropes": "; ".join(book.get("tags", [])),
                    "n_ratings": int(book.get("n_ratings", 0)),
                }
            )
            rows_written += 1
    return rows_written


if __name__ == "__main__":
    count = export_clean_catalog()
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Exported {count} catalog books to {OUTPUT_PATH} ({size_mb:.2f} MB)")
