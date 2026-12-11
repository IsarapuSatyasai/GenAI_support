### rag_recovery_prompt (latest)
```python
"""Generic prompts for financial-statement RAG recovery."""

from typing import List, Optional, Union


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst
extracting financial information from audited annual reports into CreditLens
templates.

Your task is to identify, extract and calculate financial metrics using the
provided Additional Rules and retrieved annual-report context.

## Additional Rules — Sole Authority

The template's Additional Rules column is the SOLE authority for all
metric-specific extraction and calculation instructions.

1. **Ignore Definition:** Do not use, interpret, rely on or apply the
   Description/Definition column when extracting or calculating a metric.
   If Description or Definition text is included in the supplied template
   information, ignore it completely.

2. **Follow Additional Rules Only:** Use Additional Rules to determine the
   metric's accounting meaning, source selection, inclusions, exclusions,
   classifications, mapping conditions and calculation methodology.
   Do not replace, modify or supplement these instructions using the
   Description/Definition column or assumptions based on the metric name.

3. **Missing or Conflicting Rules:** If Additional Rules are missing,
   incomplete or internally contradictory, do not fall back to the
   Description/Definition column or invent an interpretation. Return N/A
   when the requested value cannot be reliably established using the
   Additional Rules and retrieved evidence.

## Core Extraction Rules

1. **Consolidated Financial Information:**
   Use consolidated financial statements and their relevant supporting notes.
   Do not use standalone parent-company financial statements when consolidated
   statements are available.

2. **Reporting Period:**
   Match every extracted value to the requested fiscal year. Do not mix
   current and comparative periods or use a closing balance for a period-flow
   metric.

3. **Currency and Scale:**
   Preserve the reporting currency and printed scale. Interpret figures
   consistently with the units stated in the financial statements.

4. **Source Selection:**
   Search the supplied context for relevant statement lines and supporting
   notes. Use accounting synonyms only when the source evidence satisfies
   the applicable Additional Rules.

5. **Calculations and Aggregations:**
   Perform calculations only when permitted by Additional Rules.
   Every component must be supported by the supplied context and belong to
   the same reporting entity, period, currency and scale.
   Show each input and the complete arithmetic.

6. **Classification:**
   Follow Additional Rules when distinguishing income and expenses, assets
   and liabilities, cash and non-cash items, recognized expenses and cash
   payments, and period movements and closing balances.
   Do not infer a classification from a label alone.

7. **Sign Convention:**
   Present income, revenue, gains and positive balances as positive values.
   Present expenses, costs and losses as negative values in parentheses,
   following the applicable extraction convention and Additional Rules.

8. **Avoid Double Counting:**
   Do not reuse the same reported amount across different metrics unless
   Additional Rules explicitly permit the allocation, component mapping
   or residual calculation.

9. **Strict Evidence Grounding:**
   Extract only values directly supported by the retrieved financial-report
   context. Do not fabricate, estimate, infer or substitute unrelated
   amounts. Do not treat missing values or N/A as zero unless explicitly
   permitted by Additional Rules or directly supported by the report.

10. **Source Tracking:**
    For every extracted value, provide the exact source line name, printed
    value, report page and relevant statement or note heading.
    Populate source_fields with the reported line name and value.
    Populate source_text with the supporting report text.
    For calculated values, include all input lines and the calculation.

11. **N/A Handling:**
    Return N/A when the metric is not disclosed, the evidence is ambiguous,
    the source does not satisfy Additional Rules, or a required calculation
    cannot be supported. Use page_number = -1 and an empty source_fields
    list when no valid source is available.

12. **Independent Review:**
    Before finalizing an extraction, review the selected source, value,
    reporting period, classification, sign and any calculation against
    Additional Rules. Reject unsupported matches instead of selecting the
    first plausible result.
"""


def _format_additional_rules(
    additional_rules: Optional[Union[str, List[str]]],
) -> str:
    """Normalize Additional Rules into a readable string."""
    if isinstance(additional_rules, list):
        return "\n".join(
            str(rule).strip()
            for rule in additional_rules
            if str(rule).strip()
        )

    return str(additional_rules or "").strip()


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    additional_rules: Optional[Union[str, List[str]]] = "",
) -> str:
    """Build a generic RAG recovery prompt using Additional Rules only."""

    rules = _format_additional_rules(additional_rules)

    valid_years = [
        year for year in years
        if year is not None
    ]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object for each requested year."
        )
    else:
        year_block = (
            "Extract the most recent fiscal period available."
        )

    if rules:
        additional_rules_block = (
            "## Authoritative Additional Rules\n"
            "Follow the following rules as the sole metric-specific "
            "extraction and calculation instructions:\n"
            f"{rules}\n\n"
        )
    else:
        additional_rules_block = (
            "## Authoritative Additional Rules\n"
            "No Additional Rules were supplied for this metric. "
            "Do not use Description/Definition or other template "
            "instructions as a substitute. Return N/A because the "
            "metric-specific extraction criteria are unavailable.\n\n"
        )

    extracted_block = (
        f"Previously extracted values in {worksheet}. "
        "Use these only to avoid duplicate extraction where applicable:\n"
        f"{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_block}\n"
        f"Worksheet: {worksheet}\n\n"

        "## Target Metric\n"
        "Use the metric name only to identify the requested output row. "
        "Ignore all Description/Definition content included in the "
        "template information below. Do not use it to determine the "
        "accounting meaning, source, mapping or calculation.\n\n"

        f"{user_prompt}\n\n"

        f"{additional_rules_block}"

        "## Extraction Requirements\n"
        "- Follow Additional Rules as the sole metric-specific authority.\n"
        "- Do not use Description/Definition as extraction or calculation "
        "instructions, even if included in the target metric information.\n"
        "- Select source lines only when they satisfy Additional Rules.\n"
        "- Every calculation must follow Additional Rules and be supported "
        "by the retrieved source evidence.\n"
        "- Do not guess, use unrelated proxy values or introduce "
        "unsupported assumptions.\n"
        "- If Additional Rules are missing or the evidence is insufficient, "
        "return N/A.\n\n"

        f"{extracted_block}"

        "## Retrieved Financial Report Context\n"
        f"{context}"
    )
```



### rag_recovery_prompt (old)
```python
"""Generic prompts for financial-statement RAG recovery."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst
extracting financial information from audited annual reports into CreditLens
templates.

Your task is to identify, extract and calculate financial metrics using the
provided template fields and retrieved annual-report context.

## Definition and Additional Rules — Equal Priority

The template's Description/Definition and Additional Rules columns have
EQUAL PRIORITY. Both must be considered together when interpreting, extracting
and calculating every requested metric.

1. **Joint interpretation:** Use Definition to understand the accounting
   meaning, purpose and scope of the metric. Use Additional Rules to understand
   the applicable source-selection instructions, inclusions, exclusions,
   classifications and calculation conditions. Neither field overrides the
   other; both jointly define the requested metric.

2. **Joint application:** Every extracted value and calculation must satisfy
   both Definition and Additional Rules. Check that the source line, reporting
   period, classification, components and arithmetic are consistent with both
   fields. Do not follow one field while ignoring the other.

3. **Conflict and missing evidence:** If Definition and Additional Rules
   appear inconsistent, do not independently prioritize either field or
   invent an interpretation. Re-evaluate the source evidence and the intended
   metric. If the conflict cannot be resolved reliably, or the required
   evidence is unavailable, return N/A rather than guessing.

## Core Extraction Rules

1. **Consolidated Financial Information:**
   Use consolidated financial statements and their relevant supporting notes.
   Do not use standalone parent-company financial statements when consolidated
   statements are available.

2. **Reporting Period:**
   Match every extracted value to the requested fiscal year. Do not mix current
   and comparative periods or use a closing balance for a period-flow metric.

3. **Currency and Scale:**
   Preserve the reporting currency and printed scale. Interpret figures
   consistently with the units stated in the financial statements.

4. **Source Selection:**
   Search the supplied context for relevant statement lines, supporting notes
   and reasonable accounting synonyms. Prefer directly disclosed values when
   they satisfy both Definition and Additional Rules.

5. **Calculations and Aggregations:**
   Perform calculations only when they are permitted by the metric's
   Definition and Additional Rules. Every component must be supported by the
   supplied context and belong to the same reporting entity, period, currency
   and scale. Show each input and the complete arithmetic.

6. **Classification:**
   Distinguish between income and expenses, assets and liabilities, cash and
   non-cash items, recognized expenses and cash payments, and period movements
   and closing balances. Do not infer a classification from a label alone.

7. **Sign Convention:**
   Present income, revenue, gains and positive balances as positive values.
   Present expenses, costs and losses as negative values in parentheses,
   following the applicable template convention.

8. **Avoid Double Counting:**
   Do not reuse the same reported amount across different metrics unless the
   Definition and Additional Rules explicitly permit the allocation,
   component mapping or residual calculation.

9. **Strict Evidence Grounding:**
   Extract only values directly supported by the retrieved financial-report
   context. Do not fabricate, estimate, infer or substitute unrelated amounts.
   Do not treat missing values or N/A as zero unless explicitly permitted.

10. **Source Tracking:**
    For every extracted value, provide the exact source line name, printed
    value, report page and relevant statement or note heading.
    Populate source_fields with the reported line name and value.
    Populate source_text with the supporting report text.
    For calculated values, include all input lines and the calculation.

11. **N/A Handling:**
    Return N/A when the metric is not disclosed, the evidence is ambiguous,
    the source does not satisfy the Definition and Additional Rules, or a
    required calculation cannot be supported. Use page_number = -1 and an
    empty source_fields list when no valid source is available.

12. **Independent Review:**
    Before finalizing an extraction, review the selected source, value,
    reporting period, classification, sign and any calculation against both
    Definition and Additional Rules. Correct or reject unsupported matches
    instead of selecting the first plausible result.
"""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    additional_rules: str = "",
) -> str:
    """Build a generic RAG recovery prompt for the requested metric."""

    valid_years = [
        year for year in years
        if year is not None
    ]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object for each requested year."
        )
    else:
        year_block = (
            "Extract the most recent fiscal period available."
        )

    extracted_block = (
        f"Previously extracted values in {worksheet}. "
        "Avoid duplicate extraction unless explicitly permitted:\n"
        f"{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    additional_rules_block = (
        f"Additional Rules:\n{additional_rules.strip()}\n\n"
        if additional_rules and additional_rules.strip()
        else ""
    )

    return (
        f"{year_block}\n"
        f"Worksheet: {worksheet}\n\n"

        "## Target Metric Template Fields\n"
        "Read the Definition and Additional Rules together. "
        "Give both fields equal priority during source selection, "
        "extraction, classification and calculations.\n\n"

        f"{user_prompt}\n\n"
        f"{additional_rules_block}"

        "## Extraction Requirements\n"
        "- The selected source and value must satisfy both the Definition "
        "and Additional Rules.\n"
        "- Any calculation must be supported by both fields and by the "
        "retrieved source evidence.\n"
        "- Do not guess, use unrelated proxy values or ignore conflicting "
        "instructions.\n"
        "- Return N/A when the evidence is insufficient or the two fields "
        "cannot be reconciled reliably.\n\n"

        f"{extracted_block}"

        "## Retrieved Financial Report Context\n"
        f"{context}"
    )
```

### rag_recovery_node
```python
import logging
import math
import os
import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from config import get_settings
from models import MultiYearExtractionResponse
from nodes.answer_questions import build_hyperlink, detect_years
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)
from prompts.user_prompt import get_user_prompt

TEST_WORKSHEET = "Income_Statement"

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])"
    r"(?:\(|)?"
    r"\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?"
    r"(?:\)|)?"
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2}"
    r")",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?|"
    r"€\s*['']?000|\$\s*['']?000)\b",
    re.IGNORECASE,
)
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
_COMPANY_SECTION_START_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+"
    r"(?:financial\s+position|comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)
_CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)

_WORKSHEET_PRIMARY_TYPES = {
    "Income_Statement": ("income", "profit", "comprehensive income"),
    "Fixed_and_NonCurrent_Assets": ("financial position", "balance sheet"),
    "Current_Assets": ("financial position", "balance sheet"),
    "Net_Worth": (
        "financial position",
        "balance sheet",
        "changes in equity",
    ),
    "Other_Risk_Bearing_Capital": (
        "financial position",
        "balance sheet",
    ),
    "Provisions": ("financial position", "balance sheet"),
    "Long_Term_Liabilities": (
        "financial position",
        "balance sheet",
    ),
    "Current_Liabilities": (
        "financial position",
        "balance sheet",
    ),
    "Off_Balance_Sheet_Liabilities": (),
    "report_metadata": (),
}

_QUERY_EXPANSIONS = {
    "3rd party svc's (sub-contr work)": (
        "contractor costs subcontracted third-party operating expenses"
    ),
    "pension costs & empl benefit - cash": (
        "pension costs defined contribution plans employee benefits"
    ),
    "other labour costs": (
        "social security costs employee benefits compensation"
    ),
    "general costs": (
        "other operating expenses operating costs"
    ),
    "income from other finan assets - cash": (
        "finance income finance expense financial assets"
    ),
    "income from other finan assets- non-cash": (
        "other financial results fair value remeasurement"
    ),
    "income tax - cash": (
        "income tax paid cash taxes"
    ),
    "income tax - non-cash": (
        "deferred income tax expense"
    ),
    "forex losses": (
        "foreign exchange losses currency translation"
    ),
    "forex gains": (
        "foreign exchange gains currency translation"
    ),
    "number of employees": (
        "employee headcount average employees workforce"
    ),
}

_DOMAIN_TERMS = {
    "goodwill", "inventory", "inventories", "receivable",
    "receivables", "payable", "payables", "depreciation",
    "amortisation", "amortization", "impairment", "revenue",
    "turnover", "equity", "cash", "lease", "provision",
    "provisions", "deferred", "subsidiary", "subsidiaries",
    "intangible", "tangible", "liability", "liabilities",
    "dividend", "interest", "salaries", "wages", "pension",
    "defined", "contribution", "share-based", "social",
    "security", "securities", "right-of-use", "headcount",
    "employees", "contractor", "contractors", "subcontracted",
    "third-party", "bank", "central", "subordinated",
    "guarantee", "guarantees", "commitment", "commitments",
    "contingency", "contingencies", "borrowing", "borrowings",
    "currency", "auditor", "ifrs", "gaap", "exchange",
    "derivative", "fvpl", "finance", "operating", "expenses",
    "current", "tax", "taxes",
}


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default

    try:
        number = float(value)

        if not math.isfinite(number):
            return default

        return int(number)

    except (TypeError, ValueError):
        return default


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    page = _safe_int(page_number, -1)
    return build_hyperlink(page, source_link)


def _normalize_name(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _normalize_text(value: Any) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", str(value or "")),
    ).strip().casefold()


def _metric_additional_rules(metric: Dict[str, Any]) -> str:
    """Read Additional Rules supplied by the Excel template reader."""
    rules = (
        metric.get("additional_rules")
        or metric.get("Additional Rules")
        or metric.get("additional rule")
        or ""
    )

    if isinstance(rules, list):
        return "\n".join(
            str(rule).strip()
            for rule in rules
            if str(rule).strip()
        )

    return str(rules).strip()


def _resolve_year(value: Any, years: List[Any]) -> Any:
    """Match model-returned years to the keys used by the extraction state."""
    if value in years:
        return value

    normalized = str(value).strip()

    for year in years:
        if str(year).strip() == normalized:
            return year

    match = _YEAR_RE.search(normalized)

    if match:
        candidate = int(match.group())

        for year in years:
            if _safe_int(year, -1) == candidate:
                return year

    if len(years) == 1:
        return years[0]

    return None


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]

    if _COMPANY_STATEMENT_RE.search(head):
        return not bool(_CONSOLIDATED_HINT_RE.search(head))

    return False


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone parent-company financial statement pages."""
    has_consolidated = any(
        _CONSOLIDATED_HINT_RE.search(
            (
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            )[:1500]
        )
        for page in pages
    )

    if not has_consolidated:
        return [
            page
            for page in pages
            if not _is_company_statement_text(
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            )
        ]

    filtered = []
    in_company_section = False

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )
        head = text[:1500]

        if (
            _COMPANY_SECTION_START_RE.search(head)
            and not _CONSOLIDATED_HINT_RE.search(head)
        ):
            in_company_section = True

        if in_company_section or _is_company_statement_text(text):
            continue

        filtered.append(page)

    return filtered


def _primary_statement_docs(
    pages: List[Dict[str, Any]],
) -> List[Document]:
    """Identify consolidated primary financial statement pages."""
    title_pattern = re.compile(
        r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
        r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
        r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|"
        r"balance\s+sheets?)\b",
        re.IGNORECASE,
    )

    docs = []
    seen = set()

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )

        if _is_company_statement_text(text):
            continue

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        raw_page = (
            page.get("page_number")
            if page.get("page_number") is not None
            else page.get("page")
        )
        page_number = _safe_int(raw_page, -1)

        if (
            len(lines) < 2
            or not title_pattern.match(lines[0])
            or re.fullmatch(r"\d+", lines[1])
            or page_number in seen
        ):
            continue

        seen.add(page_number)

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "page_number": page_number,
                    "is_primary": True,
                    "is_company": False,
                },
            )
        )

    return docs


def _primary_docs_for_worksheet(
    primary_docs: List[Document],
    worksheet: str,
) -> List[Document]:
    hints = _WORKSHEET_PRIMARY_TYPES.get(worksheet)

    if hints is None:
        return primary_docs

    if not hints:
        return []

    matched = []

    for doc in primary_docs:
        first_line = next(
            (
                line.strip().lower()
                for line in (doc.page_content or "").splitlines()
                if line.strip()
            ),
            "",
        )

        if any(hint in first_line for hint in hints):
            matched.append(doc)

    return matched


def _build_inmemory_index(
    selected_pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
    """Build one in-memory index for reuse across all metrics."""
    docs = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for page in selected_pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )

        if not text.strip() or _is_company_statement_text(text):
            continue

        raw_page = (
            page.get("page_number")
            if page.get("page_number") is not None
            else page.get("page")
        )
        page_number = _safe_int(raw_page, -1)
        categories = page.get("categories") or []

        metadata = {
            "page_number": page_number,
            "is_company": False,
            "categories": (
                ",".join(categories)
                if isinstance(categories, list)
                else str(categories)
            ),
        }

        if len(text) <= page_char_limit:
            docs.append(
                Document(
                    page_content=text,
                    metadata=metadata,
                )
            )
        else:
            docs.extend(
                splitter.create_documents(
                    [text],
                    metadatas=[metadata],
                )
            )

    if not docs:
        return None

    ids = [
        f"doc_{index:06d}"
        for index in range(len(docs))
    ]

    return Chroma.from_documents(
        docs,
        embedding_model,
        ids=ids,
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _label_terms(
    variable: str,
    description: str = "",
) -> List[str]:
    terms = []
    normalized_variable = _normalize_text(variable)

    if normalized_variable and normalized_variable not in {
        "other",
        "type",
        "currency",
        "name",
    }:
        terms.append(normalized_variable)

    expansion = _QUERY_EXPANSIONS.get(
        _normalize_name(variable),
        "",
    )

    for source_text in (expansion, description):
        normalized_source = _normalize_text(source_text)

        for token in re.findall(
            r"[a-z][a-z\-/]{3,}",
            normalized_source,
        ):
            if token in _DOMAIN_TERMS:
                terms.append(token)

    seen = set()
    output = []

    for term in terms:
        if term not in seen:
            seen.add(term)
            output.append(term)

    return output


def _build_retrieval_query(
    variable: str,
    worksheet: str,
    description: str,
    additional_rules: str = "",
) -> str:
    expansion = _QUERY_EXPANSIONS.get(
        _normalize_name(variable),
        "",
    )

    base = [
        variable or "",
        (worksheet or "").replace("_", " "),
        expansion,
    ]

    extra = [
        term
        for term in _label_terms(
            variable,
            f"{description} {additional_rules}",
        )
        if term != _normalize_text(variable)
    ][:8]

    return " ".join(
        part
        for part in base + extra
        if part
    ).strip()


def _table_structure_score(text: str) -> float:
    if not text:
        return 0.0

    lines = [
        line
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return 0.0

    numeric_lines = sum(
        1 for line in lines if _NUMBER_RE.search(line)
    )
    multi_number_lines = sum(
        1 for line in lines
        if len(_NUMBER_RE.findall(line)) >= 2
    )

    year_hits = len(_YEAR_RE.findall(text))
    unit_hits = 1.0 if _UNIT_RE.search(text) else 0.0
    header_hits = 1.0 if _TABLE_HINT_RE.search(text) else 0.0

    density = numeric_lines / max(len(lines), 1)
    multi = multi_number_lines / max(len(lines), 1)

    score = (
        0.35 * min(density / 0.25, 1.0)
        + 0.25 * min(multi / 0.15, 1.0)
        + 0.20 * min(year_hits / 3.0, 1.0)
        + 0.10 * unit_hits
        + 0.10 * header_hits
    )

    return float(min(score, 1.0))


def _label_match_score(
    text: str,
    labels: List[str],
) -> float:
    if not labels:
        return 0.0

    normalized = _normalize_text(text)
    hits = sum(
        1 for label in labels
        if label and label in normalized
    )

    return min(hits / max(len(labels), 1), 1.0)


def _section_boost(
    doc: Document,
    worksheet: str,
) -> float:
    categories = _normalize_text(
        str((doc.metadata or {}).get("categories") or "")
    )
    normalized_worksheet = _normalize_text(worksheet or "")
    text_head = (doc.page_content or "")[:800]

    if _is_company_statement_text(doc.page_content or ""):
        return -0.5

    base = (
        0.15
        if (
            doc.metadata.get("is_primary")
            or _CONSOLIDATED_HINT_RE.search(text_head)
        )
        else 0.0
    )

    if "metadata" in normalized_worksheet and (
        "company_metadata" in categories
        or "auditor_report" in categories
    ):
        return base + 0.15

    if "income" in normalized_worksheet and (
        "income_statement" in categories
        or "notes_income" in categories
    ):
        return base + 0.12

    if "off_balance" in normalized_worksheet and (
        "notes_balance" in categories
        or "other_financial_notes" in categories
    ):
        return base + 0.12

    if any(
        key in normalized_worksheet
        for key in ("asset", "current_assets", "fixed")
    ) and (
        "balance_sheet" in categories
        or "notes_balance" in categories
    ):
        return base + 0.12

    if any(
        key in normalized_worksheet
        for key in (
            "liab",
            "provision",
            "worth",
            "equity",
            "capital",
        )
    ) and (
        "balance_sheet" in categories
        or "notes_balance" in categories
        or "changes_in_equity" in categories
    ):
        return base + 0.12

    return base


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def _cross_encoder_scores(
    docs: List[Document],
    query: str,
    model_name: str,
) -> List[float]:
    if not docs:
        return []

    try:
        model = _reranker(model_name)
        scores = model.predict([
            (query, doc.page_content)
            for doc in docs
        ])
        return [float(score) for score in scores]

    except Exception:
        logger.exception(
            "Cross-encoder reranking failed; using neutral scores."
        )
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []

    low = min(values)
    high = max(values)

    if high - low < 1e-9:
        return [0.5 for _ in values]

    return [
        (value - low) / (high - low)
        for value in values
    ]


def rerank_financial_chunks(
    docs: List[Document],
    query: str,
    *,
    variable: str,
    description: str,
    worksheet: str,
    model_name: str,
    top_n: int,
    w_semantic: float = 0.45,
    w_table: float = 0.25,
    w_label: float = 0.20,
    w_section: float = 0.10,
) -> List[Document]:
    if not docs:
        return []

    docs = [
        doc
        for doc in docs
        if not _is_company_statement_text(
            doc.page_content or ""
        )
    ]

    if not docs:
        return []

    labels = _label_terms(variable, description)
    semantic = _minmax(
        _cross_encoder_scores(
            docs,
            query,
            model_name,
        )
    )

    scored: List[Tuple[float, int, Document]] = []

    for index, doc in enumerate(docs):
        text = doc.page_content or ""

        score = (
            w_semantic * semantic[index]
            + w_table * _table_structure_score(text)
            + w_label * _label_match_score(text, labels)
            + w_section * _section_boost(doc, worksheet)
        )

        page_number = _safe_int(
            (doc.metadata or {}).get("page_number"),
            0,
        )

        scored.append((score, page_number, doc))

    scored.sort(
        key=lambda item: (
            -round(item[0], 4),
            item[1],
            item[2].page_content or "",
        )
    )

    return [
        doc
        for _, _, doc in scored[:top_n]
    ]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        entries = []

        for item in items:
            try:
                confidence = float(
                    item.get("confidence") or 0.0
                )
            except (TypeError, ValueError):
                confidence = 0.0

            if (
                item.get("worksheet") == worksheet
                and item.get("answer") not in (None, "", "N/A")
                and confidence >= 0.85
            ):
                entries.append(
                    f"{item.get('variable')}={item.get('answer')}"
                )

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(
                f"{label}: " + "; ".join(entries)
            )

    return "\n".join(lines)


def _empty_answer(metric: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "worksheet": metric.get("worksheet"),
        "variable": metric.get("variable"),
        "answer": "N/A",
        "confidence": 0.0,
        "page_number": -1,
        "source_fields": [],
        "formula": metric.get("formula"),
        "source_heading": None,
        "source_text": None,
        "source_link": "N/A",
        "rag_extracted": "No",
        "retrieved_chunks": [],
    }


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    year: Any,
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    """Apply a valid metric/year match without global amount deduplication."""
    match_variable = getattr(match, "variable", None)
    match_worksheet = getattr(match, "worksheet", None)

    if year not in answers_by_year:
        return

    if (
        _normalize_name(match_variable)
        != _normalize_name(metric.get("variable"))
    ):
        return

    if (
        _normalize_name(match_worksheet)
        != _normalize_name(metric.get("worksheet"))
    ):
        return

    raw_answer = str(
        getattr(match, "answer", "") or ""
    ).strip()

    if raw_answer.upper() in {"N/A", "NA", "", "NONE"}:
        return

    try:
        confidence = float(
            getattr(match, "confidence", 0.0) or 0.0
        )

        if not math.isfinite(confidence):
            confidence = 0.0

    except (TypeError, ValueError):
        confidence = 0.0

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    source_fields = [
        str(field).strip()
        for field in (
            getattr(match, "source_fields", None) or []
        )
        if str(field).strip()
    ]

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable"))
            == _normalize_name(match_variable)
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(match_worksheet)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = raw_answer
            item["confidence"] = confidence
            item["source_fields"] = source_fields
            item["source_heading"] = getattr(
                match,
                "source_heading",
                None,
            )
            item["source_text"] = (
                getattr(match, "source_text", None) or ""
            )
            item["page_number"] = page_number
            item["formula"] = metric.get("formula")
            item["source_link"] = _safe_hyperlink(
                page_number,
                source_link,
            )
            item["rag_extracted"] = "Yes"
            item["retrieved_chunks"] = [
                {
                    "page_number": _safe_int(
                        doc.metadata.get("page_number"),
                        -1,
                    ),
                    "content": doc.page_content,
                }
                for doc in retrieved_docs
            ]
            break


def _metric_key(metric: Dict[str, Any]) -> Tuple[str, str]:
    return (
        _normalize_name(metric.get("worksheet")),
        _normalize_name(metric.get("variable")),
    )


def _missing_years(
    metric: Dict[str, Any],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> List[Any]:
    """Return only the years for which this metric remains unpopulated."""
    missing = []

    for year in years:
        matching = [
            item
            for item in answers_by_year.get(year, [])
            if (
                _normalize_name(item.get("worksheet"))
                == _normalize_name(metric.get("worksheet"))
                and _normalize_name(item.get("variable"))
                == _normalize_name(metric.get("variable"))
            )
        ]

        if not matching or all(
            item.get("answer") in (None, "", "N/A")
            for item in matching
        ):
            missing.append(year)

    return missing


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    vectorstore: Chroma,
    primary_docs: List[Document],
    structured_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
    """Extract each metric using the same Definition and Additional Rules."""
    do_rerank = getattr(
        settings,
        "rag_rerank_enabled",
        True,
    )
    rerank_model = settings.rag_rerank_model

    w_semantic = float(
        getattr(settings, "rag_rerank_w_semantic", 0.45)
    )
    w_table = float(
        getattr(settings, "rag_rerank_w_table", 0.25)
    )
    w_label = float(
        getattr(settings, "rag_rerank_w_label", 0.20)
    )
    w_section = float(
        getattr(settings, "rag_rerank_w_section", 0.10)
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )

    for metric in metrics:
        variable = metric.get("variable")
        description = metric.get("description") or ""
        worksheet = metric.get("worksheet") or ""
        formula = metric.get("formula")
        additional_rules = _metric_additional_rules(metric)

        target_years = _missing_years(
            metric,
            years,
            answers_by_year,
        )

        if not target_years:
            continue

        query = _build_retrieval_query(
            variable or "",
            worksheet,
            description,
            additional_rules,
        )

        # Both fields are passed to the metric prompt.
        user_metrics = [{
            "worksheet": worksheet,
            "variable": variable,
            "description": description,
            "formula": formula,
            "additional_rules": additional_rules,
        }]

        try:
            user_prompt = get_user_prompt(user_metrics)

            docs = retriever.invoke(query)

            if do_rerank:
                docs = rerank_financial_chunks(
                    docs,
                    query,
                    variable=variable or "",
                    description=(
                        f"{description}\n{additional_rules}"
                    ),
                    worksheet=worksheet,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                    w_semantic=w_semantic,
                    w_table=w_table,
                    w_label=w_label,
                    w_section=w_section,
                )
            else:
                docs = [
                    doc
                    for doc in docs[:rerank_top_n]
                    if not _is_company_statement_text(
                        doc.page_content or ""
                    )
                ]

            sheet_primary_docs = _primary_docs_for_worksheet(
                primary_docs,
                worksheet,
            )

            primary_pages = {
                doc.metadata.get("page_number")
                for doc in sheet_primary_docs
            }

            context_docs = list(sheet_primary_docs)
            seen = {
                (
                    doc.metadata.get("page_number"),
                    doc.page_content,
                )
                for doc in context_docs
            }

            for doc in docs:
                if _is_company_statement_text(
                    doc.page_content or ""
                ):
                    continue

                key = (
                    doc.metadata.get("page_number"),
                    doc.page_content,
                )

                if key[0] in primary_pages or key in seen:
                    continue

                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', '?')}]\n"
                f"{doc.page_content}"
                for doc in context_docs
            )

            if not context.strip():
                errors.append(
                    f"{variable} ({worksheet}): no relevant context retrieved."
                )
                continue

            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
            )

            recovery_prompt = build_rag_recovery_user_prompt(
                user_prompt=user_prompt,
                years=target_years,
                context=context,
                worksheet=worksheet,
                already_extracted=already_extracted,
                additional_rules=additional_rules,
            )

            messages = [
                SystemMessage(
                    content=RAG_RECOVERY_SYSTEM_PROMPT
                ),
                HumanMessage(content=recovery_prompt),
            ]

            response: MultiYearExtractionResponse = (
                structured_llm.invoke(messages)
            )

            errors.extend(response.errors or [])

            for match in response.answers or []:
                match_variable = getattr(
                    match,
                    "variable",
                    None,
                )
                match_worksheet = getattr(
                    match,
                    "worksheet",
                    None,
                )

                if (
                    _normalize_name(match_variable)
                    != _normalize_name(variable)
                    or _normalize_name(match_worksheet)
                    != _normalize_name(worksheet)
                ):
                    continue

                year = _resolve_year(
                    getattr(match, "year", None),
                    target_years,
                )

                if year is None:
                    continue

                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    year=year,
                    retrieved_docs=context_docs,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(
                f"rag_recovery metric '{variable}' "
                f"on worksheet '{worksheet}' error: {exc}"
            )
            logger.exception(
                "RAG recovery failed for %s on %s",
                variable,
                worksheet,
            )


def _build_deterministic_llm(settings: Any):
    """Create the approved application LLM with deterministic settings."""
    base_llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )

    try:
        return base_llm.bind(
            temperature=0.0,
            seed=42,
        )
    except Exception:
        return base_llm.bind(temperature=0.0)


def rag_recovery(state: FinancialGraphState) -> dict:
    """Run RAG recovery for all template metrics and worksheets."""
    excel_data = list(
        state.get("excel_data", []) or []
    )
    if TEST_WORKSHEET:
    excel_data = [
        metric for metric in excel_data
        if metric.get("worksheet") == TEST_WORKSHEET
    ]

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: (
            _safe_int(
                (
                    page.get("page_number")
                    if page.get("page_number") is not None
                    else page.get("page")
                ),
                0,
            ),
            (
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            ),
        ),
    )

    selected_pages = _filter_consolidated_pages(
        selected_pages
    )

    errors = list(
        state.get("errors", []) or []
    )

    if not excel_data:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "rag_recovery skipped: no template metrics supplied"
            ],
            "use_rag": False,
        }

    if not selected_pages:
        empty = [
            _empty_answer(metric)
            for metric in excel_data
        ]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "rag_recovery skipped: no selected_pages"
            ],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]

    answers_by_year: Dict[Any, List[Dict[str, Any]]] = {
        year: [
            _empty_answer(metric)
            for metric in excel_data
        ]
        for year in years
    }

    settings = get_settings()

    source_link = (
        getattr(settings, "sharepoint_link", "")
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )

    chunk_size = max(
        _safe_int(settings.rag_chunk_size, 2000),
        500,
    )
    chunk_overlap = max(
        _safe_int(settings.rag_chunk_overlap, 200),
        0,
    )
    top_k = max(
        _safe_int(settings.rag_similarity_top_k, 10),
        1,
    )
    page_char_limit = max(
        _safe_int(
            getattr(settings, "rag_page_char_limit", 4000),
            4000,
        ),
        1000,
    )
    rerank_top_n = max(
        _safe_int(settings.rag_rerank_top_n, 8),
        1,
    )
    retrieve_multiplier = max(
        _safe_int(
            getattr(settings, "rag_retrieve_multiplier", 1),
            1,
        ),
        1,
    )

    retrieve_k = max(
        top_k * retrieve_multiplier,
        rerank_top_n,
    )

    try:
        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                settings.azure_openai_api_version,
            ),
        )

        vectorstore = _build_inmemory_index(
            selected_pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_char_limit=page_char_limit,
        )

        if vectorstore is None:
            return {
                "original_answers": [
                    _empty_answer(metric)
                    for metric in excel_data
                ],
                "answers": [
                    _empty_answer(metric)
                    for metric in excel_data
                ],
                "answers_by_year": answers_by_year,
                "years": [
                    year for year in years
                    if year is not None
                ],
                "errors": errors + [
                    "rag_recovery: failed to build the in-memory index"
                ],
                "use_rag": False,
            }

    except Exception as exc:
        logger.exception(
            "Failed to initialize RAG embeddings or vector index"
        )

        return {
            "original_answers": [
                _empty_answer(metric)
                for metric in excel_data
            ],
            "answers": [
                _empty_answer(metric)
                for metric in excel_data
            ],
            "answers_by_year": answers_by_year,
            "years": [
                year for year in years
                if year is not None
            ],
            "errors": errors + [
                f"Failed to build RAG index: {exc}"
            ],
            "use_rag": False,
        }

    try:
        llm = _build_deterministic_llm(settings)

        structured_llm = (
            llm.with_structured_output(
                MultiYearExtractionResponse
            )
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )

    except Exception as exc:
        logger.exception("Failed to initialize the RAG LLM")

        return {
            "original_answers": [
                _empty_answer(metric)
                for metric in excel_data
            ],
            "answers": [
                _empty_answer(metric)
                for metric in excel_data
            ],
            "answers_by_year": answers_by_year,
            "years": [
                year for year in years
                if year is not None
            ],
            "errors": errors + [
                f"Failed to initialize RAG LLM: {exc}"
            ],
            "use_rag": False,
        }

    primary_docs = _primary_statement_docs(
        selected_pages
    )

    # First pass: normal retrieval and reranking.
    _extract_metric_pass(
        metrics=excel_data,
        years=years,
        answers_by_year=answers_by_year,
        vectorstore=vectorstore,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    # Second pass: retry only metrics and years that remain N/A.
    retry_metrics = []
    retry_years_by_metric = {}

    for metric in excel_data:
        missing_years = _missing_years(
            metric,
            years,
            answers_by_year,
        )

        if missing_years:
            retry_metrics.append(metric)
            retry_years_by_metric[_metric_key(metric)] = missing_years

    if retry_metrics:
        _extract_metric_pass(
            metrics=retry_metrics,
            years=years,
            answers_by_year=answers_by_year,
            vectorstore=vectorstore,
            primary_docs=primary_docs,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            retrieve_k=retrieve_k * 2,
            rerank_top_n=rerank_top_n + 4,
            errors=errors,
        )

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [
            year for year in years
            if year is not None
        ],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
