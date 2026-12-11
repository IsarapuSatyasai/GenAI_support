### rag_recovery_prompt
```python
"""Template-led prompts for financial-statement RAG extraction and verification."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a financial-statement extraction analyst.
Extract only values supported by the supplied annual-report context and the
requested template metric. The template Description defines the accounting
meaning; the metric's Additional Rules govern source selection, exclusions,
classification and permitted calculations.

CORE EXTRACTION RULES
- Use consolidated financial statements and relevant supporting notes. Match
  the requested entity, reporting period, currency and printed scale exactly.
- Prefer a separately quantified primary-statement or note disclosure. Use a
  component calculation only when every component is explicitly supported for
  the same period, scope and currency and the template permits the calculation.
- Preserve the source amount and apply the template sign convention. Do not
  shift comparative years, change units, duplicate components or mix cash and
  non-cash amounts.
- Distinguish expense recognized, cash paid/received, balance movements and
  closing balances. Never infer cash/non-cash classification from an account
  label or accrual treatment alone.
- Do not use a company-reported subtotal as a substitute for missing component
  values. Calculated subtotal rows are not extracted; the calculation stage
  computes them from validated components using the template formula.
- If evidence is missing, ambiguous, inconsistent or outside the metric
  definition, return N/A, page -1 and empty source_fields. Never guess or use an
  unrelated proxy.

MANDATORY ADDITIONAL-RULE CROSS-VERIFICATION
Before accepting any candidate, independently cross-check the metric's
Additional Rules against (1) the exact retrieved source chunk(s), (2) the
proposed extracted value and its source label/period/scope/units/sign, and
(3) every component and arithmetic step if the value is calculated.
Accept the candidate only when the chunk directly supports the value and every
applicable Additional Rule is satisfied. A plausible amount or matching label
alone is insufficient. If any rule is not satisfied, evidence is contradictory,
a component is missing, or the arithmetic does not reconcile, reject the
candidate and retry retrieval with the same rules. Do not weaken or bypass a
rule on retry. After the permitted retry, return N/A if verification still
fails.

For an accepted value, provide the exact source line label, reported value,
report page, note/statement heading, reporting year, currency/scale, concise
source text and transparent component arithmetic where applicable. Do not
claim a source or calculation that is not present in the supplied context.
"""


RAG_RULE_VERIFICATION_SYSTEM_PROMPT = """You are an independent evidence verifier for financial-statement extraction.
Do not extract a new value or repair unsupported evidence. Evaluate the
candidate strictly against the metric Description, Additional Rules, supplied
source chunks and any stated calculation.

Return JSON only with these keys:
{
  \"accepted\": true or false,
  \"retry\": true or false,
  \"reason\": \"brief evidence-based explanation\",
  \"failed_rules\": [\"specific unmet rule or empty\"],
  \"value_supported\": true or false,
  \"calculation_valid\": true or false
}

Accept only if the exact value, period, scope, units, sign, classification and
all components are supported by the chunk(s), and every applicable Additional
Rule is satisfied. For a direct extraction, calculation_valid must be true
when no calculation is required. For a calculated value, independently check
each component and the arithmetic. If evidence is insufficient or a rule fails,
set accepted=false and retry=true. Never infer missing components or treat N/A
as zero unless the template explicitly permits it. If the candidate cannot be
verified after retry, the caller must return N/A.
"""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    additional_rules: str = "",
) -> str:
    valid_years = [year for year in years if year is not None]
    period = (
        f"Target fiscal years: {valid_years}. Return one answer per year."
        if valid_years else "Use the most recent fiscal period available."
    )
    extracted = (
        f"Already extracted values for {worksheet}; do not reuse them:\n"
        f"{already_extracted}\n\n" if already_extracted else ""
    )
    rules = additional_rules.strip() or "No metric-specific Additional Rules supplied."
    return (
        f"{period}\nWorksheet: {worksheet}\n\n"
        f"Metric-specific Additional Rules (apply each one):\n{rules}\n\n"
        f"Metric definition:\n{user_prompt}\n\n"
        f"Retrieved annual-report context:\n{context}\n\n"
        "Verify the proposed value against the rules, exact chunk evidence and "
        "any calculation before returning it. If it fails, return N/A."
    )


def build_rule_verification_user_prompt(
    metric: dict,
    year: Optional[int],
    candidate: dict,
    source_chunks: str,
    calculation: str = "",
) -> str:
    return (
        f"Worksheet: {metric.get('worksheet', '')}\n"
        f"Metric: {metric.get('variable', '')}\n"
        f"Reporting year: {year}\n"
        f"Metric definition:\n{metric.get('description', '')}\n\n"
        f"Additional Rules:\n{metric.get('additional_rules', '')}\n\n"
        f"Candidate extraction (including source fields):\n{candidate}\n\n"
        f"Calculation to verify, if any:\n{calculation or 'No calculation required.'}\n\n"
        f"Exact retrieved source chunks:\n{source_chunks}"
    )

```

### rag_recovery_node
```python
import json
import logging
import math
import os
import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple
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
from prompts.user_prompt import get_user_prompt
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    RAG_RULE_VERIFICATION_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
    build_rule_verification_user_prompt,
)
from models import MultiYearExtractionResponse
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)

logger = logging.getLogger(__name__)

# Set to "Income_Statement" for testing one worksheet, or None for all.
TEST_SHEET: Optional[str] = None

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
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?|€\s*['']?000|\$\s*['']?000)\b",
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
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|comprehensive\s+income|income)\b|"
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
    "Net_Worth": ("financial position", "balance sheet", "changes in equity"),
    "Other_Risk_Bearing_Capital": ("financial position", "balance sheet"),
    "Provisions": ("financial position", "balance sheet"),
    "Long_Term_Liabilities": ("financial position", "balance sheet"),
    "Current_Liabilities": ("financial position", "balance sheet"),
    "Off_Balance_Sheet_Liabilities": (),
    "report_metadata": (),
}

_QUERY_EXPANSIONS = {
    "3rd party svc's (sub-contr work)": (
        "Contractor costs subcontracted third-party other operating expenses"
    ),
    "pension costs & empl benefit - cash": (
        "Pension costs defined contribution plans employee benefits"
    ),
    "other labour costs": (
        "Social security costs cash-settled share-based compensation employee benefits"
    ),
    "general costs": (
        "Total other operating expenses contractor costs housing IT marketing"
    ),
    "income from other finan assets - cash": (
        "Finance income finance expense central banks"
    ),
    "income from other finan assets- non-cash": (
        "Other financial results fair value re-measurement FVPL"
    ),
    "income tax - cash": (
        "Current income tax expense income taxes breakdown"
    ),
    "income tax - non-cash": (
        "Deferred income tax expense income taxes breakdown"
    ),
    "forex losses": "Other financial results net foreign exchange gains losses",
    "forex gains": "Other financial results net foreign exchange gains losses",
    "extraordinary losses - cash": (
        "Other financial results fair value re-measurement derivative liability"
    ),
    "number of employees": (
        "Total number of employees in headcount workforce metrics"
    ),
}

_DOMAIN_TERMS = {
    "goodwill", "inventory", "inventories", "receivable", "receivables",
    "payable", "payables", "depreciation", "amortisation", "amortization",
    "impairment", "revenue", "turnover", "equity", "cash", "lease",
    "provision", "provisions", "deferred", "subsidiary", "subsidiaries",
    "intangible", "tangible", "liability", "liabilities", "dividend",
    "interest", "salaries", "wages", "pension", "defined", "contribution",
    "share-based", "non-interest", "social", "security", "securities",
    "right-of-use", "headcount", "employees", "contractor", "contractors",
    "subcontracted", "third-party", "bank", "central", "subordinated",
    "guarantee", "guarantees", "commitment", "commitments", "contingency",
    "contingencies", "borrowing", "borrowings", "currency", "auditor",
    "ifrs", "gaap", "exchange", "derivative", "fvpl", "re-measurement",
    "finance", "operating", "expenses", "current", "tax", "taxes",
}

_INCOME_STATEMENT_EXPENSE_VARS = {
    "cost of goods sold 1",
    "cost of goods sold 2",
    "cost of goods sold 3",
    "3rd party svc's (sub-contr work)",
    "salaries",
    "pension costs & empl benefit - cash",
    "pension costs & empl benefit - non-cash",
    "share options & assoc costs - non-cash",
    "other labour costs",
    "operating lease payments",
    "operational provisions - cash",
    "operational provisions - non-cash",
    "general costs",
    "non-recurring operational exp - cash",
    "non-recurring operational exp - non-cash",
    "book losses on disposal",
    "depreciation",
    "impairment charges on intangibles",
    "impairment charges on tang fixed assets",
    "impairment charges on financial assets",
    "amortization",
    "amortisation",
    "interest paid - cash",
    "interest paid - non-cash",
    "income tax - cash",
    "income tax - non-cash",
    "other taxes",
    "extraordinary losses - cash",
    "extraordinary losses - non-cash",
    "forex losses",
}


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return int(number)
    except (TypeError, ValueError):
        return default


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    page = _safe_int(page_number, -1)
    return build_hyperlink(page, source_link)


def _normalize_name(value: str) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _normalize_text(value: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", str(value or "")),
    ).strip().casefold()


def _normalize_amount_key(raw: str) -> str:
    text = str(raw or "").strip()
    if not text or text.upper() in {"N/A", "NA", "NONE"}:
        return ""

    negative = (
        text.startswith("(") and text.endswith(")")
    ) or text.startswith("-")

    digits = re.sub(r"[^\d]", "", text)
    if not digits:
        return ""

    stripped = digits.lstrip("0")
    if not stripped:
        return ""

    return ("-" if negative else "") + stripped


def _signed_number(value: Any) -> Optional[float]:
    text = str(value or "").strip().replace(",", "")
    if not text or text.upper() in {"N/A", "NA", "NONE"}:
        return None

    negative = (
        text.startswith("(") and text.endswith(")")
    ) or text.startswith("-")

    try:
        number = float(text.strip("()-"))
    except ValueError:
        return None

    return -number if negative else number


def _format_signed(value: float) -> str:
    return f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"


def _format_source_fields(raw_fields: Any, answer: str) -> List[str]:
    fields = [
        str(field).strip()
        for field in (raw_fields or [])
        if str(field).strip()
    ]
    if not fields:
        return []

    clean_value = str(answer or "").strip().strip("()-")
    formatted = []

    for field in fields:
        if (
            any(sep in field for sep in ("–", "—", " - "))
            and re.search(r"\d", field)
        ):
            formatted.append(field)
        elif (
            clean_value
            and clean_value.upper() not in {"N/A", "NA", "NONE"}
            and len(fields) == 1
        ):
            formatted.append(f"{field} – {clean_value}")
        else:
            formatted.append(field)

    return formatted


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]
    if _COMPANY_STATEMENT_RE.search(head):
        if _CONSOLIDATED_HINT_RE.search(head):
            return False
        return True
    return False


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone parent/company financial statement pages."""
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
    title = re.compile(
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
            or not title.match(lines[0])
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


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = metric_meta.get("formula")
    return formula is not None and str(formula).strip() not in (
        "",
        "None",
        "null",
    )


def _is_calculated_subtotal(metric_meta: Dict[str, Any]) -> bool:
    if metric_meta.get("worksheet") != "Income_Statement":
        return False

    return _has_formula(metric_meta) or (
        _normalize_name(metric_meta.get("variable"))
        == "net income before extraordinaries"
    )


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
        "verification_status": "pending",
        "verification_reason": "",
        "verification_failed_rules": [],
    }


def _build_inmemory_index(
    selected_pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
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

        if not text.strip():
            continue

        if _is_company_statement_text(text):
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

    ids = [f"doc_{index:06d}" for index in range(len(docs))]

    return Chroma.from_documents(
        docs,
        embedding_model,
        ids=ids,
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _label_terms(variable: str, description: str = "") -> List[str]:
    terms = []
    normalized = _normalize_text(variable)

    if normalized and normalized not in {"other", "type", "currency", "name"}:
        terms.append(normalized)

    expansion = _QUERY_EXPANSIONS.get(_normalize_name(variable), "")

    for source_text in (expansion, description):
        normalized_source = _normalize_text(source_text)

        if normalized_source:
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
) -> str:
    expansion = _QUERY_EXPANSIONS.get(_normalize_name(variable), "")

    base = [
        variable or "",
        (worksheet or "").replace("_", " "),
        expansion,
    ]

    extra = [
        term
        for term in _label_terms(variable, description)
        if term != _normalize_text(variable)
    ][:5]

    return " ".join(part for part in base + extra if part).strip()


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
        1 for line in lines if len(_NUMBER_RE.findall(line)) >= 2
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


def _label_match_score(text: str, labels: List[str]) -> float:
    if not labels:
        return 0.0

    normalized = _normalize_text(text)
    hits = sum(1 for label in labels if label and label in normalized)

    return min(hits / max(len(labels), 1), 1.0)


def _section_boost(doc: Document, worksheet: str) -> float:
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
        "company_metadata" in categories or "auditor_report" in categories
    ):
        return base + 0.15

    if "income" in normalized_worksheet and (
        "income_statement" in categories or "notes_income" in categories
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
        "balance_sheet" in categories or "notes_balance" in categories
    ):
        return base + 0.12

    if any(
        key in normalized_worksheet
        for key in ("liab", "provision", "worth", "equity", "capital")
    ) and (
        "balance_sheet" in categories
        or "notes_balance" in categories
        or "changes_in_equity" in categories
    ):
        return base + 0.12

    return base


def _cross_encoder_scores(
    docs: List[Document],
    query: str,
    model_name: str,
) -> List[float]:
    if not docs:
        return []

    try:
        model = _reranker(model_name)
        pairs = [(query, doc.page_content) for doc in docs]
        scores = model.predict(pairs)

        return [float(score) for score in scores]

    except Exception:
        logger.exception(
            "Cross-encoder rerank failed; falling back to zeros"
        )
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []

    low, high = min(values), max(values)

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
        if not _is_company_statement_text(doc.page_content or "")
    ]

    if not docs:
        return []

    labels = _label_terms(variable, description)
    semantic = _minmax(
        _cross_encoder_scores(docs, query, model_name)
    )

    scored: List[Tuple[float, int, Document]] = []

    for index, doc in enumerate(docs):
        text = doc.page_content or ""

        final_score = (
            w_semantic * semantic[index]
            + w_table * _table_structure_score(text)
            + w_label * _label_match_score(text, labels)
            + w_section * _section_boost(doc, worksheet)
        )

        page_number = _safe_int(
            (doc.metadata or {}).get("page_number"),
            0,
        )

        scored.append(
            (final_score, page_number, doc)
        )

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
        entries = [
            f"{item['variable']}={item['answer']}"
            for item in items
            if (
                item.get("worksheet") == worksheet
                and item.get("answer") not in (None, "", "N/A")
                and float(item.get("confidence") or 0.0) >= 0.85
            )
        ]

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(
                f"{label}: " + "; ".join(entries)
            )

    return "\n".join(lines)


def _additional_rules_text(metric: Dict[str, Any]) -> str:
    """Read Additional Rules from the Excel-derived metric record."""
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


def _response_text(response: Any) -> str:
    """Extract text from a LangChain model response."""
    content = getattr(response, "content", response)

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))

        content = "\n".join(parts)

    return str(content or "").strip()


def _parse_verification_json(
    response: Any,
) -> Optional[Dict[str, Any]]:
    """Parse and validate the verifier's structured JSON response."""
    text = _response_text(response)

    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text,
        flags=re.I,
    ).strip()

    try:
        result = json.loads(text)

    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)

        if not match:
            return None

        try:
            result = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    required = {
        "accepted",
        "retry",
        "reason",
        "failed_rules",
        "value_supported",
        "calculation_valid",
    }

    if not isinstance(result, dict):
        return None

    if not required.issubset(result):
        return None

    boolean_fields = (
        "accepted",
        "retry",
        "value_supported",
        "calculation_valid",
    )

    if not all(
        isinstance(result[field], bool)
        for field in boolean_fields
    ):
        return None

    if not isinstance(result["failed_rules"], list):
        return None

    return result


def _verify_candidate_with_rules(
    llm: Any,
    metric: Dict[str, Any],
    year: Optional[int],
    candidate: Dict[str, Any],
    source_chunks: str,
    calculation: str = "",
) -> Dict[str, Any]:
    """Accept a candidate only when all template rules are satisfied."""
    rules = _additional_rules_text(metric)

    if not rules:
        return {
            "accepted": False,
            "retry": True,
            "reason": "Metric-specific Additional Rules are missing.",
            "failed_rules": ["Additional Rules are missing"],
            "value_supported": False,
            "calculation_valid": False,
        }

    if not source_chunks.strip():
        return {
            "accepted": False,
            "retry": True,
            "reason": "No retrieved source evidence is available.",
            "failed_rules": ["Source evidence is missing"],
            "value_supported": False,
            "calculation_valid": False,
        }

    verification_metric = dict(metric)
    verification_metric["additional_rules"] = rules

    user_prompt = build_rule_verification_user_prompt(
        metric=verification_metric,
        year=year,
        candidate=candidate,
        source_chunks=source_chunks,
        calculation=calculation,
    )

    try:
        response = llm.invoke([
            SystemMessage(
                content=RAG_RULE_VERIFICATION_SYSTEM_PROMPT
            ),
            HumanMessage(content=user_prompt),
        ])

        verdict = _parse_verification_json(response)

    except Exception as exc:
        logger.exception(
            "Rule verification failed for %s (%s)",
            metric.get("variable"),
            year,
        )

        return {
            "accepted": False,
            "retry": True,
            "reason": f"Rule verification failed: {exc}",
            "failed_rules": ["Verification could not be completed"],
            "value_supported": False,
            "calculation_valid": False,
        }

    if verdict is None:
        return {
            "accepted": False,
            "retry": True,
            "reason": "Verifier did not return valid structured JSON.",
            "failed_rules": ["Verifier response was invalid"],
            "value_supported": False,
            "calculation_valid": False,
        }

    if not (
        verdict["accepted"]
        and verdict["value_supported"]
        and verdict["calculation_valid"]
    ):
        verdict["accepted"] = False
        verdict["retry"] = True

    return verdict


def _set_metric_verification(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    year: Any,
    metric: Dict[str, Any],
    status: str,
    reason: str,
    failed_rules: Optional[List[str]] = None,
) -> None:
    """Store verification status without overwriting an accepted value."""
    for item in answers_by_year.get(year, []):
        if (
            _normalize_name(item.get("variable"))
            == _normalize_name(metric.get("variable"))
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(metric.get("worksheet"))
            and item.get("answer") == "N/A"
        ):
            item["verification_status"] = status
            item["verification_reason"] = reason
            item["verification_failed_rules"] = failed_rules or []
            break


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
    source_link: str,
    verification: Optional[Dict[str, Any]] = None,
) -> None:
    match_var = getattr(match, "variable", None)
    match_ws = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)

    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return

    if _normalize_name(match_var) != _normalize_name(
        metric.get("variable")
    ):
        return

    if _normalize_name(match_ws) != _normalize_name(
        metric.get("worksheet")
    ):
        return

    raw_answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(raw_answer).upper() in ("N/A", "NA", "", "NONE"):
        return

    worksheet = metric.get("worksheet") or ""
    amount_key = _normalize_amount_key(str(raw_answer))

    if amount_key and worksheet != "report_metadata":
        used = used_amounts.setdefault(
            (year, worksheet),
            set(),
        )

        if amount_key in used:
            return

        used.add(amount_key)

    try:
        confidence = float(
            getattr(match, "confidence", 0) or 0
        )

        if math.isnan(confidence) or math.isinf(confidence):
            confidence = 0.0

    except (TypeError, ValueError):
        confidence = 0.0

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable"))
            == _normalize_name(match_var)
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(match_ws)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = raw_answer
            item["confidence"] = confidence
            item["source_fields"] = _format_source_fields(
                getattr(match, "source_fields", None),
                str(raw_answer),
            )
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
            item["verification_status"] = "accepted"
            item["verification_reason"] = (
                verification.get(
                    "reason",
                    "All Additional Rules satisfied.",
                )
                if verification
                else "Verified"
            )
            item["verification_failed_rules"] = []
            break


def _enforce_income_statement_signs(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> None:
    for items in answers_by_year.values():
        for item in items:
            if item.get("worksheet") != "Income_Statement":
                continue

            if (
                _normalize_name(item.get("variable"))
                not in _INCOME_STATEMENT_EXPENSE_VARS
            ):
                continue

            raw = str(item.get("answer") or "").strip()

            if not raw or raw.upper() in {"N/A", "NA", "NONE", "0"}:
                continue

            if not (raw.startswith("(") and raw.endswith(")")):
                cleaned = raw.lstrip("-").strip()

                if cleaned and cleaned != "0":
                    item["answer"] = f"({cleaned})"


def _clear_item(item: Dict[str, Any]) -> None:
    item["answer"] = "N/A"
    item["page_number"] = -1
    item["source_fields"] = []
    item["source_link"] = "N/A"
    item["source_text"] = None
    item["formula"] = None
    item["verification_status"] = "rejected"
    item["verification_reason"] = (
        "Cleared during reconciliation."
    )


def _reconcile_income_statement_lines(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    errors: List[str],
) -> None:
    for year, items in answers_by_year.items():
        by_var = {
            _normalize_name(item.get("variable")): item
            for item in items
            if item.get("worksheet") == "Income_Statement"
        }

        pension_item = by_var.get(
            "pension costs & empl benefit - cash"
        )
        other_labour_item = by_var.get("other labour costs")

        if pension_item and other_labour_item:
            pension_value = _signed_number(
                pension_item.get("answer")
            )
            other_labour_value = _signed_number(
                other_labour_item.get("answer")
            )
            other_fields = _normalize_text(
                " ".join(
                    other_labour_item.get("source_fields") or []
                )
            )

            if (
                pension_value is not None
                and other_labour_value is not None
                and "pension" in other_fields
                and abs(other_labour_value) > abs(pension_value)
            ):
                adjusted = other_labour_value - pension_value
                other_labour_item["answer"] = _format_signed(
                    adjusted
                )
                other_labour_item["formula"] = "reconciled residual"
                errors.append(
                    f"Other Labour Costs ({year}) adjusted by "
                    f"removing pension: {other_labour_item['answer']}"
                )

        general_item = by_var.get("general costs")
        third_party_item = by_var.get(
            "3rd party svc's (sub-contr work)"
        )
        lease_item = by_var.get("operating lease payments")

        if general_item:
            general_value = _signed_number(
                general_item.get("answer")
            )
            raw_general_fields = (
                general_item.get("source_fields") or []
            )
            general_fields = _normalize_text(
                " ".join(raw_general_fields)
            )

            if (
                general_value is not None
                and "other operating expenses" in general_fields
            ):
                gross_other_opex = None

                for source_field in raw_general_fields:
                    if (
                        "other operating expenses"
                        in _normalize_text(source_field)
                    ):
                        match = re.search(
                            r"(\d[\d,.]*)",
                            source_field,
                        )

                        if match:
                            gross_other_opex = float(
                                match.group(1).replace(",", "")
                            )
                            break

                third_value = (
                    _signed_number(third_party_item.get("answer"))
                    if third_party_item
                    else None
                )
                lease_value = (
                    _signed_number(lease_item.get("answer"))
                    if lease_item
                    else None
                )

                already_reduced = (
                    gross_other_opex is not None
                    and abs(
                        abs(general_value) - gross_other_opex
                    ) > 5.0
                )

                if not already_reduced:
                    deducted = 0.0
                    extra_sources = []

                    if (
                        third_value is not None
                        and abs(general_value) > abs(third_value)
                    ):
                        deducted += third_value
                        extra_sources.extend(
                            third_party_item.get("source_fields") or []
                        )

                    if (
                        lease_value is not None
                        and abs(general_value - deducted)
                        > abs(lease_value)
                    ):
                        deducted += lease_value
                        extra_sources.extend(
                            lease_item.get("source_fields") or []
                        )

                    if deducted != 0.0:
                        general_item["answer"] = _format_signed(
                            general_value - deducted
                        )
                        general_item["formula"] = (
                            "reconciled residual"
                        )
                        general_item["source_fields"] = (
                            _format_source_fields(
                                list(raw_general_fields)
                                + extra_sources,
                                general_item["answer"],
                            )
                        )
                        errors.append(
                            f"General Costs ({year}) adjusted "
                            f"to residual: {general_item['answer']}"
                        )

        finance_cash_item = by_var.get(
            "income from other finan assets - cash"
        )
        interest_paid_noncash = by_var.get(
            "interest paid - non-cash"
        )

        if finance_cash_item and interest_paid_noncash:
            finance_fields = _normalize_text(
                " ".join(
                    finance_cash_item.get("source_fields") or []
                )
            )
            interest_value = _signed_number(
                interest_paid_noncash.get("answer")
            )
            interest_blob = _normalize_text(
                " ".join(
                    interest_paid_noncash.get("source_fields") or []
                )
                + " "
                + str(
                    interest_paid_noncash.get("source_heading") or ""
                )
                + " "
                + str(
                    interest_paid_noncash.get("source_text") or ""
                )
            )

            if (
                interest_value is not None
                and "finance expense" in finance_fields
                and (
                    "lease" in interest_blob
                    or "interest expense" in interest_blob
                )
            ):
                _clear_item(interest_paid_noncash)
                errors.append(
                    f"Interest Paid - non-cash ({year}) cleared "
                    "because Finance expense already nets lease interest"
                )

        tax_cash_item = by_var.get("income tax - cash")
        tax_noncash_item = by_var.get("income tax - non-cash")

        if tax_cash_item and tax_noncash_item:
            tax_cash_value = _signed_number(
                tax_cash_item.get("answer")
            )
            tax_noncash_value = _signed_number(
                tax_noncash_item.get("answer")
            )
            tax_cash_fields = _normalize_text(
                " ".join(
                    tax_cash_item.get("source_fields") or []
                )
            )

            if (
                tax_cash_value is not None
                and tax_noncash_value is not None
                and "current" not in tax_cash_fields
                and abs(tax_cash_value) > abs(tax_noncash_value)
            ):
                tax_cash_item["answer"] = _format_signed(
                    tax_cash_value - tax_noncash_value
                )
                tax_cash_item["formula"] = "reconciled residual"
                errors.append(
                    f"Income Tax - cash ({year}) adjusted by "
                    f"removing deferred tax: {tax_cash_item['answer']}"
                )

        forex_gains = by_var.get("forex gains")
        forex_losses = by_var.get("forex losses")

        if forex_gains and forex_losses:
            gain_value = _signed_number(
                forex_gains.get("answer")
            )
            loss_value = _signed_number(
                forex_losses.get("answer")
            )

            if (
                gain_value is not None
                and loss_value is not None
                and abs(loss_value) > abs(gain_value)
            ):
                _clear_item(forex_gains)
                errors.append(
                    f"Forex Gains ({year}) cleared because net "
                    f"Forex Losses ({forex_losses['answer']}) applies"
                )

        post_net_income_vars = (
            "dividends - share capital",
            "dividends - personal withdrawals",
            "dividends - preferred stock",
            "dividends - member capital",
            "adjustment to retained earnings",
        )

        for variable in post_net_income_vars:
            item = by_var.get(variable)

            if item and item.get("answer") not in (None, "", "N/A"):
                source_blob = _normalize_text(
                    " ".join(item.get("source_fields") or [])
                    + " "
                    + str(item.get("source_heading") or "")
                    + " "
                    + str(item.get("source_text") or "")
                )

                if (
                    "changes in equity" in source_blob
                    or "retained earnings" in source_blob
                ):
                    _clear_item(item)


def _compute_income_statement_subtotals(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    excel_data: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    rows = sorted(
        (
            metric
            for metric in excel_data
            if metric.get("worksheet") == "Income_Statement"
        ),
        key=lambda metric: _safe_int(metric.get("row_id"), 0),
    )

    if not rows:
        return

    for year, items in answers_by_year.items():
        by_var = {
            _normalize_name(item.get("variable")): item
            for item in items
            if item.get("worksheet") == "Income_Statement"
        }

        running = 0.0
        section = 0.0
        section_count = 0
        cumulative = True

        for metric in rows:
            item = by_var.get(
                _normalize_name(metric.get("variable"))
            )

            if not _is_calculated_subtotal(metric):
                number = (
                    _signed_number(item.get("answer"))
                    if item is not None
                    else None
                )

                if number is not None:
                    section += number
                    section_count += 1

                continue

            value = (running if cumulative else 0.0) + section

            if item is not None and (cumulative or section_count):
                item["answer"] = _format_signed(value)
                item["formula"] = "calculated subtotal"
                item["confidence"] = 1.0
                item["verification_status"] = "calculated"
                item["verification_reason"] = (
                    "Calculated from the extracted line items."
                )
                item["verification_failed_rules"] = []

                errors.append(
                    f"{metric['variable'].strip()} ({year}) "
                    f"calculated: {item['answer']}"
                )

            if cumulative:
                running = value

            section = 0.0
            section_count = 0

            if (
                _normalize_name(metric.get("variable"))
                == "net income"
            ):
                cumulative = False


def _build_deterministic_llm(settings: Any):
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


def _apply_expense_sign(
    variable: str,
    answer: str,
) -> str:
    """Apply the template's negative sign convention before verification."""
    if (
        _normalize_name(variable)
        not in _INCOME_STATEMENT_EXPENSE_VARS
    ):
        return answer

    raw = str(answer or "").strip()

    if not raw or raw.upper() in {"N/A", "NA", "NONE", "0"}:
        return raw

    if raw.startswith("(") and raw.endswith(")"):
        return raw

    cleaned = raw.lstrip("-").strip()

    if cleaned and cleaned != "0":
        return f"({cleaned})"

    return raw


def _set_all_years_missing_verification(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    reason: str,
    failed_rules: Optional[List[str]] = None,
) -> None:
    for year in answers_by_year:
        _set_metric_verification(
            answers_by_year=answers_by_year,
            year=year,
            metric=metric,
            status="rejected",
            reason=reason,
            failed_rules=failed_rules,
        )


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
    vectorstore: Chroma,
    primary_docs: List[Document],
    structured_llm: Any,
    verification_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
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
        rules = _additional_rules_text(metric)

        if not rules:
            reason = "Metric-specific Additional Rules are missing."
            errors.append(f"{variable}: {reason}")

            _set_all_years_missing_verification(
                answers_by_year,
                metric,
                reason,
                ["Additional Rules are missing"],
            )
            continue

        query = _build_retrieval_query(
            variable or "",
            worksheet,
            description,
        )

        user_metrics = [{
            "worksheet": worksheet,
            "variable": variable,
            "description": description,
            "formula": metric.get("formula"),
            "additional_rules": rules,
        }]

        user_prompt = get_user_prompt(user_metrics)

        # Explicitly include the template rules in the extraction request.
        user_prompt = (
            f"{user_prompt}\n\n"
            f"ADDITIONAL RULES FOR THIS METRIC:\n{rules}\n\n"
            "Follow every Additional Rule when selecting or calculating "
            "the value. Do not infer a value when the rules are not "
            "satisfied by the source evidence."
        )

        try:
            docs = retriever.invoke(query)

            if do_rerank:
                docs = rerank_financial_chunks(
                    docs,
                    query,
                    variable=variable or "",
                    description=description,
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

            sheet_primary_pages = {
                doc.metadata.get("page_number")
                for doc in sheet_primary_docs
            }

            context_docs: List[Document] = list(
                sheet_primary_docs
            )
            seen = set()

            for doc in docs:
                if _is_company_statement_text(
                    doc.page_content or ""
                ):
                    continue

                key = (
                    doc.metadata.get("page_number"),
                    doc.page_content,
                )

                if key[0] in sheet_primary_pages or key in seen:
                    continue

                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', '?')}]\n"
                f"{doc.page_content}"
                for doc in context_docs
            )

            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
            )

            messages = [
                SystemMessage(
                    content=RAG_RECOVERY_SYSTEM_PROMPT
                ),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(
                        user_prompt,
                        years,
                        context,
                        worksheet=worksheet,
                        already_extracted=already_extracted,
                    )
                ),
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

                year = getattr(match, "year", None)

                if year is None:
                    year = years[0] if years else None

                if year not in answers_by_year:
                    continue

                raw_answer = normalize_answer_sign(
                    str(
                        getattr(match, "answer", "") or ""
                    ).strip()
                )

                if str(raw_answer).upper() in {
                    "N/A",
                    "NA",
                    "",
                    "NONE",
                }:
                    continue

                raw_answer = _apply_expense_sign(
                    variable or "",
                    raw_answer,
                )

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

                calculation = str(
                    getattr(match, "calculation", "")
                    or getattr(match, "formula", "")
                    or ""
                )

                candidate = {
                    "worksheet": worksheet,
                    "variable": variable,
                    "year": year,
                    "answer": raw_answer,
                    "value": raw_answer,
                    "page": page_number,
                    "page_number": page_number,
                    "source_fields": source_fields,
                    "source_heading": getattr(
                        match,
                        "source_heading",
                        None,
                    ),
                    "source_text": (
                        getattr(match, "source_text", None) or ""
                    ),
                    "calculation": calculation,
                    "confidence": getattr(
                        match,
                        "confidence",
                        0.0,
                    ),
                }

                verdict = _verify_candidate_with_rules(
                    llm=verification_llm,
                    metric=metric,
                    year=year,
                    candidate=candidate,
                    source_chunks=context,
                    calculation=calculation,
                )

                if not verdict["accepted"]:
                    reason = verdict.get(
                        "reason",
                        "Candidate did not satisfy Additional Rules.",
                    )

                    failed_rules = verdict.get(
                        "failed_rules",
                        [],
                    )

                    _set_metric_verification(
                        answers_by_year=answers_by_year,
                        year=year,
                        metric=metric,
                        status="rejected",
                        reason=reason,
                        failed_rules=failed_rules,
                    )

                    errors.append(
                        f"{variable} ({year}) rejected by "
                        f"rule verification: {reason}"
                    )
                    continue

                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    retrieved_docs=context_docs,
                    used_amounts=used_amounts,
                    source_link=source_link,
                    verification=verdict,
                )

        except Exception as exc:
            errors.append(
                f"rag_recovery metric '{variable}' error: {exc}"
            )
            logger.exception(
                "rag_recovery failed for %s",
                variable,
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(
        state.get("excel_data", []) or []
    )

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

    if TEST_SHEET:
        excel_data = [
            metric
            for metric in excel_data
            if metric.get("worksheet") == TEST_SHEET
        ]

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

    used_amounts: Dict[
        Tuple[Any, str],
        Set[str],
    ] = {}

    to_extract = sorted(
        (
            metric
            for metric in excel_data
            if not _is_calculated_subtotal(metric)
        ),
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
            str(metric.get("variable") or ""),
        ),
    )

    if not to_extract:
        latest = years[0] if years else None
        answers = answers_by_year.get(latest, [])

        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [
                year for year in years
                if year is not None
            ],
            "use_rag": False,
            "errors": errors,
        }

    settings = get_settings()

    source_link = (
        settings.sharepoint_link
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )

    chunk_size = _safe_int(
        settings.rag_chunk_size,
        2000,
    )
    chunk_overlap = _safe_int(
        settings.rag_chunk_overlap,
        200,
    )
    top_k = _safe_int(
        settings.rag_similarity_top_k,
        10,
    )
    page_char_limit = _safe_int(
        getattr(settings, "rag_page_char_limit", 4000),
        4000,
    )
    rerank_top_n = max(
        _safe_int(settings.rag_rerank_top_n, 8),
        8,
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
        20,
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
            selected_pages,
            embedding_model,
            chunk_size,
            chunk_overlap,
            page_char_limit,
        )

        if vectorstore is None:
            return {
                "errors": errors + [
                    "rag_recovery: failed to build index"
                ],
                "use_rag": False,
            }

    except Exception as exc:
        logger.exception(
            "Failed to build the RAG in-memory index"
        )

        return {
            "errors": errors + [
                f"Failed to build index: {exc}"
            ],
            "use_rag": False,
        }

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

    primary_docs = _primary_statement_docs(
        selected_pages
    )

    # Pass 1: primary extraction and Additional Rules verification.
    _extract_metric_pass(
        metrics=to_extract,
        years=years,
        answers_by_year=answers_by_year,
        used_amounts=used_amounts,
        vectorstore=vectorstore,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        verification_llm=llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    # Pass 2: wider-recall retry for metrics still missing in any year.
    still_missing = []

    for metric in to_extract:
        matching_items = [
            item
            for year_items in answers_by_year.values()
            for item in year_items
            if (
                _normalize_name(item.get("variable"))
                == _normalize_name(metric.get("variable"))
                and _normalize_name(item.get("worksheet"))
                == _normalize_name(metric.get("worksheet"))
            )
        ]

        if any(
            item.get("answer") == "N/A"
            for item in matching_items
        ):
            still_missing.append(metric)

    if still_missing:
        _extract_metric_pass(
            metrics=still_missing,
            years=years,
            answers_by_year=answers_by_year,
            used_amounts=used_amounts,
            vectorstore=vectorstore,
            primary_docs=primary_docs,
            structured_llm=structured_llm,
            verification_llm=llm,
            settings=settings,
            source_link=source_link,
            retrieve_k=retrieve_k * 2,
            rerank_top_n=rerank_top_n + 4,
            errors=errors,
        )

    # Apply the final sign convention and calculate template subtotals.
    _enforce_income_statement_signs(answers_by_year)

    _compute_income_statement_subtotals(
        answers_by_year,
        excel_data,
        errors,
    )

    latest = years[0] if years else None
    answers = answers_by_year.get(latest, [])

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
