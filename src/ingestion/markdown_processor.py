"""Markdown processor for financial research documents."""

import re
from pathlib import Path
from typing import Any

import markdown
from markdown.extensions.tables import TableExtension


class MarkdownProcessor:
    """
    Processes Markdown documents with structure preservation.

    Extracts headers, sections, and tables from markdown files.
    """

    def __init__(self):
        """Initialize the Markdown processor."""
        self.md = markdown.Markdown(
            extensions=[
                TableExtension(),
                "fenced_code",
                "toc",
            ]
        )

    def process(self, file_path: Path | str) -> dict[str, Any]:
        """
        Process a Markdown file and extract structured content.

        Args:
            file_path: Path to the Markdown file

        Returns:
            Dictionary containing extracted content and structure
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Markdown file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            raw_content = f.read()

        result = {
            "filename": file_path.name,
            "raw_content": raw_content,
            "sections": [],
            "tables": [],
            "full_text": "",
            "total_pages": 1,  # Markdown treated as single page
        }

        # Extract sections by headers
        result["sections"] = self._extract_sections(raw_content)

        # Extract tables
        result["tables"] = self._extract_tables(raw_content)

        # Get plain text content
        result["full_text"] = self._to_plain_text(raw_content)

        return result

    def _extract_sections(self, content: str) -> list[dict[str, Any]]:
        """
        Extract sections based on markdown headers.

        Args:
            content: Raw markdown content

        Returns:
            List of section dictionaries
        """
        sections = []

        # Split by headers
        header_pattern = r'^(#{1,6})\s+(.+)$'
        lines = content.split('\n')

        current_section = {
            "level": 0,
            "title": "Introduction",
            "content": [],
        }

        for line in lines:
            header_match = re.match(header_pattern, line)
            if header_match:
                # Save previous section
                if current_section["content"]:
                    current_section["content"] = '\n'.join(current_section["content"])
                    sections.append(current_section)

                # Start new section
                level = len(header_match.group(1))
                title = header_match.group(2).strip()
                current_section = {
                    "level": level,
                    "title": title,
                    "content": [],
                }
            else:
                current_section["content"].append(line)

        # Add final section
        if current_section["content"]:
            current_section["content"] = '\n'.join(current_section["content"])
            sections.append(current_section)

        return sections

    def _extract_tables(self, content: str) -> list[dict[str, Any]]:
        """
        Extract markdown tables from content.

        Args:
            content: Raw markdown content

        Returns:
            List of table dictionaries
        """
        tables = []

        # Pattern for markdown tables
        table_pattern = r'(\|[^\n]+\|\n\|[-:\s|]+\|\n(?:\|[^\n]+\|\n?)+)'

        matches = re.finditer(table_pattern, content)

        for idx, match in enumerate(matches):
            table_text = match.group(1)
            parsed_table = self._parse_table(table_text)

            if parsed_table:
                tables.append({
                    "table_index": idx,
                    "content": table_text,
                    "parsed": parsed_table,
                    "page_number": 1,
                })

        return tables

    def _parse_table(self, table_text: str) -> list[list[str]]:
        """
        Parse a markdown table into a 2D list.

        Args:
            table_text: Raw markdown table text

        Returns:
            2D list of table cells
        """
        rows = []
        lines = table_text.strip().split('\n')

        for line in lines:
            # Skip separator line
            if re.match(r'^\|[-:\s|]+\|$', line):
                continue

            # Parse cells
            cells = [
                cell.strip()
                for cell in line.split('|')[1:-1]
            ]
            if cells:
                rows.append(cells)

        return rows

    def _to_plain_text(self, content: str) -> str:
        """
        Convert markdown to plain text.

        Args:
            content: Raw markdown content

        Returns:
            Plain text content
        """
        # Remove markdown formatting
        text = content

        # Remove headers markers
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

        # Remove bold/italic
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        text = re.sub(r'__([^_]+)__', r'\1', text)
        text = re.sub(r'_([^_]+)_', r'\1', text)

        # Remove links but keep text
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

        # Remove code blocks
        text = re.sub(r'```[^`]*```', '', text, flags=re.DOTALL)
        text = re.sub(r'`([^`]+)`', r'\1', text)

        # Clean up whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def extract_metadata_hints(self, content: dict[str, Any]) -> dict[str, Any]:
        """
        Extract metadata hints from Markdown content.

        Args:
            content: Processed markdown content

        Returns:
            Dictionary of potential metadata values
        """
        hints = {
            "potential_tickers": [],
            "potential_dates": [],
            "potential_analysts": [],
            "title": None,
        }

        full_text = content.get("full_text", "")
        sections = content.get("sections", [])

        # Get title from first H1
        for section in sections:
            if section.get("level") == 1:
                hints["title"] = section.get("title")
                break

        # Find potential ticker symbols
        ticker_pattern = r'\b[A-Z]{1,5}\b'
        potential_tickers = re.findall(ticker_pattern, full_text)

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

        return hints
