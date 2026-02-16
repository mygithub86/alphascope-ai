"""PDF processor with layout-aware extraction for financial documents."""

import re
from pathlib import Path
from typing import Any

import pdfplumber
from pdfplumber.page import Page

from ..models import DocumentMetadata


class PDFProcessor:
    """
    Processes PDF documents with layout-aware extraction.

    Preserves financial tables and extracts structured content
    suitable for accurate retrieval.
    """

    def __init__(self, preserve_tables: bool = True):
        """
        Initialize the PDF processor.

        Args:
            preserve_tables: Whether to extract and preserve tables separately
        """
        self.preserve_tables = preserve_tables

    def process(self, file_path: Path | str) -> dict[str, Any]:
        """
        Process a PDF file and extract content with structure.

        Args:
            file_path: Path to the PDF file

        Returns:
            Dictionary containing extracted content and metadata
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        if not file_path.suffix.lower() == ".pdf":
            raise ValueError(f"Expected PDF file, got: {file_path.suffix}")

        result = {
            "filename": file_path.name,
            "pages": [],
            "tables": [],
            "total_pages": 0,
            "full_text": "",
        }

        with pdfplumber.open(file_path) as pdf:
            result["total_pages"] = len(pdf.pages)

            for page_num, page in enumerate(pdf.pages, start=1):
                page_content = self._extract_page_content(page, page_num)
                result["pages"].append(page_content)
                result["full_text"] += page_content["text"] + "\n\n"

                if self.preserve_tables and page_content["tables"]:
                    result["tables"].extend(page_content["tables"])

        return result

    def _extract_page_content(self, page: Page, page_num: int) -> dict[str, Any]:
        """
        Extract content from a single PDF page.

        Args:
            page: pdfplumber Page object
            page_num: Page number (1-indexed)

        Returns:
            Dictionary with page text, tables, and metadata
        """
        content = {
            "page_number": page_num,
            "text": "",
            "tables": [],
            "headers": [],
        }

        # Extract tables first
        tables = page.extract_tables()
        table_bboxes = []

        if self.preserve_tables and tables:
            for idx, table in enumerate(tables):
                if table and any(row for row in table if any(cell for cell in row)):
                    formatted_table = self._format_table(table)
                    content["tables"].append({
                        "page_number": page_num,
                        "table_index": idx,
                        "content": formatted_table,
                        "raw": table,
                    })

            # Get table bounding boxes to exclude from text extraction
            table_finder = page.find_tables()
            table_bboxes = [t.bbox for t in table_finder]

        # Extract text (excluding table regions if preserving tables)
        if table_bboxes and self.preserve_tables:
            # Create a filtered page without table regions
            filtered_page = page
            for bbox in table_bboxes:
                filtered_page = filtered_page.outside_bbox(bbox)
            text = filtered_page.extract_text() or ""
        else:
            text = page.extract_text() or ""

        content["text"] = self._clean_text(text)

        # Extract potential headers (larger font text at top of page)
        content["headers"] = self._extract_headers(page)

        return content

    def _format_table(self, table: list[list[str | None]]) -> str:
        """
        Format a table as a readable string.

        Args:
            table: 2D list of table cells

        Returns:
            Formatted table string
        """
        if not table:
            return ""

        # Clean cells and calculate column widths
        cleaned_table = []
        for row in table:
            cleaned_row = [
                str(cell).strip() if cell else ""
                for cell in row
            ]
            cleaned_table.append(cleaned_row)

        if not cleaned_table:
            return ""

        # Calculate max width per column
        num_cols = max(len(row) for row in cleaned_table)
        col_widths = [0] * num_cols

        for row in cleaned_table:
            for i, cell in enumerate(row):
                if i < num_cols:
                    col_widths[i] = max(col_widths[i], len(cell))

        # Format as markdown-style table
        lines = []
        for row_idx, row in enumerate(cleaned_table):
            padded_cells = []
            for i in range(num_cols):
                cell = row[i] if i < len(row) else ""
                padded_cells.append(cell.ljust(col_widths[i]))
            lines.append("| " + " | ".join(padded_cells) + " |")

            # Add header separator after first row
            if row_idx == 0:
                separator = ["-" * width for width in col_widths]
                lines.append("| " + " | ".join(separator) + " |")

        return "\n".join(lines)

    def _extract_headers(self, page: Page) -> list[str]:
        """
        Extract potential section headers from page.

        Args:
            page: pdfplumber Page object

        Returns:
            List of potential header strings
        """
        headers = []
        chars = page.chars

        if not chars:
            return headers

        # Group characters by approximate font size
        font_sizes: dict[float, list[str]] = {}
        current_line = ""
        current_size = 0.0

        for char in chars:
            size = round(char.get("size", 12), 1)
            if size != current_size:
                if current_line.strip() and current_size > 12:
                    if current_size not in font_sizes:
                        font_sizes[current_size] = []
                    font_sizes[current_size].append(current_line.strip())
                current_line = char.get("text", "")
                current_size = size
            else:
                current_line += char.get("text", "")

        # Get text with largest font sizes as headers
        if font_sizes:
            max_size = max(font_sizes.keys())
            headers = font_sizes.get(max_size, [])

        return headers[:5]  # Limit to top 5 headers

    def _clean_text(self, text: str) -> str:
        """
        Clean extracted text.

        Args:
            text: Raw extracted text

        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)

        # Remove page numbers and headers/footers patterns
        text = re.sub(r'\n\d+\n', '\n', text)
        text = re.sub(r'Page \d+ of \d+', '', text)

        return text.strip()

    def extract_metadata_hints(self, content: dict[str, Any]) -> dict[str, Any]:
        """
        Extract metadata hints from PDF content.

        Args:
            content: Processed PDF content

        Returns:
            Dictionary of potential metadata values
        """
        hints = {
            "potential_tickers": [],
            "potential_dates": [],
            "potential_analysts": [],
        }

        full_text = content.get("full_text", "")

        # Find potential ticker symbols (1-5 uppercase letters)
        ticker_pattern = r'\b[A-Z]{1,5}\b'
        potential_tickers = re.findall(ticker_pattern, full_text)

        # Filter common non-ticker words
        non_tickers = {
            "THE", "AND", "FOR", "WITH", "THIS", "THAT", "FROM",
            "HAVE", "WILL", "ARE", "NOT", "BUT", "ALL", "CAN",
            "CEO", "CFO", "IPO", "ETF", "GDP", "EPS", "PE", "ROE",
            "YTD", "QOQ", "YOY", "USA", "USD", "EUR", "GBP",
        }
        hints["potential_tickers"] = [
            t for t in set(potential_tickers)
            if t not in non_tickers and len(t) >= 2
        ]

        # Find potential dates
        date_patterns = [
            r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
            r'\b\d{4}-\d{2}-\d{2}\b',
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
        ]
        for pattern in date_patterns:
            hints["potential_dates"].extend(re.findall(pattern, full_text))

        # Find potential analyst names (look for "Analyst:" patterns)
        analyst_pattern = r'(?:Analyst|Author|Written by|Prepared by)[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)'
        analyst_matches = re.findall(analyst_pattern, full_text)
        hints["potential_analysts"] = analyst_matches[:5]

        return hints
