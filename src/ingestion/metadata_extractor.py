"""Metadata extraction for financial research documents."""

import re
from datetime import date, datetime
from typing import Any

from openai import OpenAI

from ..models import AssetClass, DocumentMetadata
from ..utils.config import get_settings


class MetadataExtractor:
    """
    Extracts metadata from financial documents using rules and LLM.

    Extracts:
    - Ticker symbols
    - Asset class
    - Publication date
    - Analyst name
    """

    # Common ticker symbols to validate against
    KNOWN_TICKERS = {
        "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "META", "NVDA", "TSLA",
        "JPM", "BAC", "WFC", "GS", "MS", "C", "USB", "PNC",
        "JNJ", "PFE", "UNH", "MRK", "ABBV", "TMO", "ABT", "DHR",
        "XOM", "CVX", "COP", "SLB", "EOG", "PXD", "MPC", "VLO",
        "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "BND", "AGG",
    }

    # Words that look like tickers but aren't
    NON_TICKERS = {
        "THE", "AND", "FOR", "WITH", "THIS", "THAT", "FROM", "HAVE",
        "WILL", "ARE", "NOT", "BUT", "ALL", "CAN", "CEO", "CFO",
        "IPO", "ETF", "GDP", "EPS", "ROE", "ROA", "ROI", "YTD",
        "QOQ", "YOY", "USA", "USD", "EUR", "GBP", "JPY", "CNY",
        "NYSE", "NASDAQ", "SEC", "FED", "FOMC", "CPI", "PPI",
    }

    def __init__(self, use_llm: bool = True):
        """
        Initialize the metadata extractor.

        Args:
            use_llm: Whether to use LLM for enhanced extraction
        """
        self.use_llm = use_llm
        self.settings = get_settings()

        if use_llm and self.settings.openai_api_key:
            self.llm_client = OpenAI(api_key=self.settings.openai_api_key)
        else:
            self.llm_client = None

    def extract(
        self,
        content: dict[str, Any],
        filename: str,
        hints: dict[str, Any] | None = None,
    ) -> DocumentMetadata:
        """
        Extract metadata from document content.

        Args:
            content: Processed document content
            filename: Original filename
            hints: Hints from processor (potential values)

        Returns:
            DocumentMetadata object
        """
        hints = hints or {}
        full_text = content.get("full_text", "")

        # Extract components
        tickers = self._extract_tickers(full_text, hints.get("potential_tickers", []))
        asset_class = self._extract_asset_class(full_text, tickers)
        pub_date = self._extract_date(full_text, hints.get("potential_dates", []))
        analyst = self._extract_analyst(full_text, hints.get("potential_analysts", []))
        title = self._extract_title(content, hints.get("title"))

        # Use LLM for enhanced extraction if available
        if self.llm_client and self.use_llm:
            llm_metadata = self._llm_extract(full_text[:4000])  # First 4000 chars

            # Merge LLM results (prefer rule-based if available)
            if not tickers and llm_metadata.get("tickers"):
                tickers = llm_metadata["tickers"]
            if asset_class == AssetClass.UNKNOWN and llm_metadata.get("asset_class"):
                asset_class = llm_metadata["asset_class"]
            if not analyst and llm_metadata.get("analyst"):
                analyst = llm_metadata["analyst"]

        return DocumentMetadata(
            filename=filename,
            ticker=tickers[0] if tickers else None,
            tickers=tickers,
            asset_class=asset_class,
            publication_date=pub_date,
            analyst=analyst,
            title=title,
            total_pages=content.get("total_pages", 1),
            source_type="pdf" if "pages" in content else "markdown",
        )

    def _extract_tickers(
        self,
        text: str,
        hints: list[str],
    ) -> list[str]:
        """Extract ticker symbols from text."""
        tickers = set()

        # Check for explicit ticker mentions
        ticker_patterns = [
            r'\(([A-Z]{1,5})\)',  # (AAPL)
            r'ticker[:\s]+([A-Z]{1,5})',  # ticker: AAPL
            r'symbol[:\s]+([A-Z]{1,5})',  # symbol: AAPL
            r'\$([A-Z]{1,5})\b',  # $AAPL
        ]

        for pattern in ticker_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                ticker = match.upper()
                if self._is_valid_ticker(ticker):
                    tickers.add(ticker)

        # Check hints against known tickers
        for hint in hints:
            if hint in self.KNOWN_TICKERS:
                tickers.add(hint)

        # Look for known tickers in text
        for known_ticker in self.KNOWN_TICKERS:
            if re.search(rf'\b{known_ticker}\b', text):
                tickers.add(known_ticker)

        return sorted(list(tickers))

    def _is_valid_ticker(self, ticker: str) -> bool:
        """Check if a string is likely a valid ticker."""
        if len(ticker) < 1 or len(ticker) > 5:
            return False
        if ticker in self.NON_TICKERS:
            return False
        if not ticker.isalpha():
            return False
        return True

    def _extract_asset_class(
        self,
        text: str,
        tickers: list[str],
    ) -> AssetClass:
        """Determine asset class from text content."""
        text_lower = text.lower()

        # Check for explicit asset class mentions
        asset_class_keywords = {
            AssetClass.EQUITY: [
                "equity", "stock", "shares", "eps", "dividend", "market cap",
                "p/e ratio", "earnings", "revenue growth",
            ],
            AssetClass.FIXED_INCOME: [
                "bond", "fixed income", "yield", "coupon", "maturity",
                "credit rating", "treasury", "corporate debt",
            ],
            AssetClass.COMMODITIES: [
                "commodity", "commodities", "gold", "silver", "oil", "crude",
                "natural gas", "agricultural", "metals",
            ],
            AssetClass.FX: [
                "forex", "currency", "exchange rate", "fx", "dollar",
                "euro", "yen", "pound sterling",
            ],
            AssetClass.DERIVATIVES: [
                "derivative", "option", "futures", "swap", "forward",
                "strike price", "expiration", "volatility",
            ],
            AssetClass.REAL_ESTATE: [
                "real estate", "reit", "property", "commercial real estate",
                "residential", "mortgage",
            ],
            AssetClass.ALTERNATIVES: [
                "alternative", "hedge fund", "private equity", "venture capital",
                "cryptocurrency", "crypto", "bitcoin",
            ],
        }

        scores = {ac: 0 for ac in AssetClass}

        for asset_class, keywords in asset_class_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    scores[asset_class] += 1

        # Get highest scoring asset class
        max_score = max(scores.values())
        if max_score > 0:
            for asset_class, score in scores.items():
                if score == max_score:
                    return asset_class

        # Default to Equity if tickers found
        if tickers:
            return AssetClass.EQUITY

        return AssetClass.UNKNOWN

    def _extract_date(
        self,
        text: str,
        hints: list[str],
    ) -> date | None:
        """Extract publication date from text."""
        # Try to parse hint dates first
        for hint in hints:
            parsed = self._parse_date(hint)
            if parsed:
                return parsed

        # Look for date patterns in text
        date_patterns = [
            (r'(?:published|date)[:\s]+(\w+\s+\d{1,2},?\s+\d{4})', '%B %d, %Y'),
            (r'(?:published|date)[:\s]+(\d{1,2}/\d{1,2}/\d{4})', '%m/%d/%Y'),
            (r'(?:published|date)[:\s]+(\d{4}-\d{2}-\d{2})', '%Y-%m-%d'),
            (r'(\w+\s+\d{1,2},?\s+\d{4})', '%B %d, %Y'),
        ]

        for pattern, date_format in date_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                parsed = self._parse_date(match.group(1), date_format)
                if parsed:
                    return parsed

        return None

    def _parse_date(self, date_str: str, fmt: str | None = None) -> date | None:
        """Parse a date string into a date object."""
        formats = [fmt] if fmt else [
            '%B %d, %Y',
            '%B %d %Y',
            '%m/%d/%Y',
            '%d/%m/%Y',
            '%Y-%m-%d',
        ]

        date_str = date_str.replace(',', '')

        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt).date()
            except ValueError:
                continue

        return None

    def _extract_analyst(
        self,
        text: str,
        hints: list[str],
    ) -> str | None:
        """Extract analyst name from text."""
        # Check hints first
        if hints:
            return hints[0]

        # Look for analyst patterns
        analyst_patterns = [
            r'(?:analyst|author|written by|prepared by)[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+),\s*(?:CFA|PhD|MD|MBA)',
        ]

        for pattern in analyst_patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip()

        return None

    def _extract_title(
        self,
        content: dict[str, Any],
        hint: str | None,
    ) -> str | None:
        """Extract document title."""
        if hint:
            return hint

        # Try to get from first page headers
        pages = content.get("pages", [])
        if pages and pages[0].get("headers"):
            return pages[0]["headers"][0]

        # Try sections
        sections = content.get("sections", [])
        for section in sections:
            if section.get("level") == 1:
                return section.get("title")

        return None

    def _llm_extract(self, text: str) -> dict[str, Any]:
        """Use LLM for enhanced metadata extraction."""
        if not self.llm_client:
            return {}

        prompt = f"""Extract metadata from this financial research document excerpt.
Return JSON with these fields (use null if not found):
- tickers: list of stock ticker symbols mentioned
- asset_class: one of "Equity", "Fixed Income", "Commodities", "FX", "Derivatives", "Real Estate", "Alternatives"
- analyst: name of the analyst/author
- publication_date: date in YYYY-MM-DD format

Document excerpt:
{text}

Return only valid JSON, no explanation."""

        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=200,
            )

            result_text = response.choices[0].message.content or "{}"
            # Clean up response
            result_text = result_text.strip()
            if result_text.startswith("```"):
                result_text = re.sub(r'^```\w*\n?', '', result_text)
                result_text = re.sub(r'\n?```$', '', result_text)

            import json
            result = json.loads(result_text)

            # Convert asset_class string to enum
            if result.get("asset_class"):
                try:
                    result["asset_class"] = AssetClass(result["asset_class"])
                except ValueError:
                    result["asset_class"] = None

            return result

        except Exception:
            return {}
