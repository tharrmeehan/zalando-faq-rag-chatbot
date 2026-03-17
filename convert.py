import logging
import sys
from pathlib import Path

from docx2pdf import convert

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

INPUT_DIR = Path(__file__).parent / "input_files"
OUTPUT_DIR = Path(__file__).parent / "data"


def main() -> None:
    """Convert all .docx files in input_files/ to PDFs in data/."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    docx_files = list(INPUT_DIR.glob("*.docx"))
    if not docx_files:
        logger.error("No .docx files found in %s", INPUT_DIR)
        sys.exit(1)

    logger.info("Found %d .docx file(s) to process.", len(docx_files))

    for docx_path in docx_files:
        pdf_path = OUTPUT_DIR / (docx_path.stem + ".pdf")
        if pdf_path.exists():
            logger.info("Skipping %s (PDF already exists)", docx_path.name)
            continue
        try:
            logger.info("Converting %s ...", docx_path.name)
            convert(str(docx_path), str(pdf_path))
            logger.info("Saved: %s", pdf_path.name)
        except Exception as exc:
            logger.error("Failed to convert %s: %s", docx_path.name, exc)
            sys.exit(1)

    logger.info("Conversion complete. PDFs are in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
