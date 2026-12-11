### rag_recovery_prompt
```python
"""Template-led prompts for financial-statement RAG extraction."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a financial-statement extraction analyst.
Extract only values supported by the supplied consolidated annual-report context
and the requested CreditLens template metric. Use the metric definition and its
Additional Rules from the template as the authority for source selection,
classification, exclusions and calculations.

Return one answer per requested fiscal year. Match the exact reporting period,
consolidation scope, currency and printed scale. Preserve the source value and
apply the template sign convention: income/gains and positive balances are
positive; expenses/losses are negative. Do not change units or shift comparative
years.

Use relevant primary statements and supporting notes. Prefer a directly
reported, separately quantified line; combine components only when the template
rule requires it and every component is evidenced for the same period and scope.
Do not duplicate an amount across metrics, mix cash and non-cash classifications,
or infer a classification from an account name alone.

If evidence is absent, ambiguous, from the wrong entity/period, or insufficient
to satisfy the template definition and Additional Rules, return N/A, page -1,
and empty source_fields. Never guess or use an unrelated proxy. Provide exact
source line labels, values, page, heading and concise supporting source_text.
For calculated subtotal rows, return N/A during extraction; the calculation
engine handles them from validated component rows. Do not return a reported
subtotal as a substitute for missing components.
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
    rule_text = (
        f"Template Additional Rules for this metric:\n{additional_rules}\n\n"
        if additional_rules else ""
    )
    return (
        f"{period}\nWorksheet: {worksheet}\n\n"
        f"{rule_text}{extracted}Metric definition:\n{user_prompt}\n\n"
        f"Retrieved annual-report context:\n{context}"
    )

```

### rag_recovery_node
```python
"""Template-led RAG recovery for financial statement extraction."""

from typing import Any, Dict, List, Optional, Tuple, Set
import logging
import math
import os
import re
import unicodedata
from uuid import uuid4
from functools import lru_cache

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from config import get_settings
from prompts.user_prompt import get_user_prompt
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)
from models import MultiYearExtractionResponse
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])(?:\(|)?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?(?:\)|)?"
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:consolidated\s+(?:statement|balance\s+sheet|income|"
    r"profit|cash\s*flow)|statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2})",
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
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|"
    r"comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)
_CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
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
    "income tax - cash": "Current income tax expense income taxes breakdown",
    "income tax - non-cash": "Deferred income tax expense income taxes breakdown",
    "forex losses": "Other financial results net foreign exchange gains losses",
    "forex gains": "Other financial results net foreign exchange gains losses",
    "extraordinary losses - cash": (
        "Other financial results fair value re-measurement derivative liability"
    ),
    "number of employees": "Total number of employees in headcount workforce metrics",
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
    return build_hyperlink(_safe_int(page_number, -1), source_link)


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


def _norm_key(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _normalize_amount_key(raw: str) -> str:
    value = str(raw or "").strip()
    if not value or value.upper() in {"N/A", "NA", "NONE"}:
        return ""
    negative = (
        value.startswith("(") and value.endswith(")")
    ) or value.startswith("-")
    digits = re.sub(r"[^\d]", "", value)
    if not digits:
        return ""
    digits = digits.lstrip("0")
    if not digits:
        return ""
    return ("-" if negative else "") + digits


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


def _attach_template_rules(
    excel_data: List[Dict[str, Any]],
    excel_path: Optional[str],
) -> List[Dict[str, Any]]:
    """Attach Additional Rules using worksheet and variable as a composite key."""
    if not excel_path or not os.path.isfile(excel_path):
        logger.warning("Template rules unavailable: Excel path not found.")
        return [dict(metric) for metric in excel_data]

    try:
        sheets = pd.read_excel(
            excel_path,
            sheet_name=None,
            dtype=object,
        )
    except Exception:
        logger.exception("Unable to read Additional Rules from template.")
        return [dict(metric) for metric in excel_data]

    rules = {}
    for worksheet, frame in sheets.items():
        columns = {_norm_key(col): col for col in frame.columns}
        variable_col = columns.get("variable")
        rules_col = (
            columns.get("additional rules")
            or columns.get("additional_rule")
        )
        if variable_col is None or rules_col is None:
            continue

        for _, row in frame.iterrows():
            variable = row.get(variable_col)
            rule = row.get(rules_col)
            if pd.notna(variable) and pd.notna(rule):
                rule_text = str(rule).strip()
                if rule_text:
                    rules[(worksheet, _norm_key(variable))] = rule_text

    enriched = []
    for metric in excel_data:
        item = dict(metric)
        key = (
            item.get("worksheet", ""),
            _norm_key(item.get("variable")),
        )
        item["additional_rules"] = rules.get(
            key,
            item.get("additional_rules", ""),
        )
        enriched.append(item)

    return enriched


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]
    if _COMPANY_STATEMENT_RE.search(head):
        return not bool(_CONSOLIDATED_HINT_RE.search(head))
    return False


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude parent-company statements when consolidated statements exist."""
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
            page for page in pages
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


def _has_formula(metric: Dict[str, Any]) -> bool:
    formula = metric.get("formula")
    return (
        formula is not None
        and str(formula).strip().casefold() not in {
            "", "none", "null", "nan", "-"
        }
    )


def _is_calculated_subtotal(metric: Dict[str, Any]) -> bool:
    if metric.get("worksheet") != "Income_Statement":
        return False

    variable = _normalize_name(metric.get("variable"))
    calculated_names = {
        "gross income",
        "sustainable ebitda",
        "ebitda",
        "ebit",
        "ebt",
        "net income before extraordinaries",
        "net income",
        "dividends and adjustments",
    }
    return _has_formula(metric) or variable in calculated_names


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
                Document(page_content=text, metadata=metadata)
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


def _label_terms(
    variable: str,
    description: str = "",
    additional_rules: str = "",
) -> List[str]:
    terms = []
    variable_text = _normalize_text(variable)

    if variable_text and variable_text not in {
        "other", "type", "currency", "name"
    }:
        terms.append(variable_text)

    expansion = _QUERY_EXPANSIONS.get(
        _normalize_name(variable),
        "",
    )

    for source_text in (expansion, description, additional_rules):
        normalized = _normalize_text(source_text)
        if not normalized:
            continue

        for token in re.findall(r"[a-z][a-z\-/]{3,}", normalized):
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
        description or "",
        expansion,
    ]
    extra = [
        term
        for term in _label_terms(
            variable,
            description,
            additional_rules,
        )
        if term != _normalize_text(variable)
    ][:10]

    return " ".join(
        part.strip()
        for part in base
        if part and part.strip()
    ) + " " + " ".join(extra)


def _table_structure_score(text: str) -> float:
    if not text:
        return 0.0

    lines = [line for line in text.splitlines() if line.strip()]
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
    metadata = doc.metadata or {}
    categories = _normalize_text(
        str(metadata.get("categories") or "")
    )
    normalized_sheet = _normalize_text(worksheet or "")
    text_head = (doc.page_content or "")[:800]

    if _is_company_statement_text(doc.page_content or ""):
        return -0.5

    base = (
        0.15
        if metadata.get("is_primary")
        or _CONSOLIDATED_HINT_RE.search(text_head)
        else 0.0
    )

    if "metadata" in normalized_sheet and (
        "company_metadata" in categories
        or "auditor_report" in categories
    ):
        return base + 0.15

    if "income" in normalized_sheet and (
        "income_statement" in categories
        or "notes_income" in categories
    ):
        return base + 0.12

    if "off_balance" in normalized_sheet and (
        "notes_balance" in categories
        or "other_financial_notes" in categories
    ):
        return base + 0.12

    if any(
        key in normalized_sheet
        for key in ("asset", "current_assets", "fixed")
    ) and (
        "balance_sheet" in categories
        or "notes_balance" in categories
    ):
        return base + 0.12

    if any(
        key in normalized_sheet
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
        pairs = [
            (query, doc.page_content)
            for doc in docs
        ]
        scores = model.predict(pairs)
        return [float(score) for score in scores]
    except Exception:
        logger.exception("Cross-encoder reranking failed.")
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
    additional_rules: str = "",
    w_semantic: float = 0.45,
    w_table: float = 0.25,
    w_label: float = 0.20,
    w_section: float = 0.10,
) -> List[Document]:
    if not docs:
        return []

    docs = [
        doc for doc in docs
        if not _is_company_statement_text(doc.page_content or "")
    ]
    if not docs:
        return []

    labels = _label_terms(
        variable,
        description,
        additional_rules,
    )
    semantic = _minmax(
        _cross_encoder_scores(docs, query, model_name)
    )

    scored = []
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
        scored.append((final_score, page_number, doc))

    scored.sort(
        key=lambda item: (
            -round(item[0], 4),
            item[1],
            item[2].page_content or "",
        )
    )
    return [
        doc for _, __, doc in scored[:top_n]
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
            if item.get("worksheet") == worksheet
            and item.get("answer") not in (None, "", "N/A")
            and float(item.get("confidence") or 0.0) >= 0.85
        ]

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))

    return "\n".join(lines)


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
    source_link: str,
) -> None:
    match_variable = getattr(match, "variable", None)
    match_worksheet = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)

    if year is None:
        year = years[0] if years else None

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

    raw_answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )
    if str(raw_answer).upper() in {"N/A", "NA", "", "NONE"}:
        return

    worksheet = metric.get("worksheet") or ""
    amount_key = _normalize_amount_key(str(raw_answer))

    if amount_key and worksheet != "report_metadata":
        used = used_amounts.setdefault((year, worksheet), set())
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
            == _normalize_name(match_variable)
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(match_worksheet)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = raw_answer
            item["confidence"] = confidence
            item["source_fields"] = _format_source_fields(
                getattr(match, "source_fields", None),
                str(raw_answer),
            )
            item["source_heading"] = getattr(
                match, "source_heading", None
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


def _enforce_income_statement_signs(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> None:
    for items in answers_by_year.values():
        for item in items:
            if item.get("worksheet") != "Income_Statement":
                continue

            variable = _normalize_name(item.get("variable"))
            if variable not in _INCOME_STATEMENT_EXPENSE_VARS:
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
    item["confidence"] = 0.0
    item["rag_extracted"] = "No"
    item["retrieved_chunks"] = []


def _reconcile_income_statement_lines(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    errors: List[str],
) -> None:
    for year, items in answers_by_year.items():
        by_variable = {
            _normalize_name(item.get("variable")): item
            for item in items
            if item.get("worksheet") == "Income_Statement"
        }

        pension_item = by_variable.get(
            "pension costs & empl benefit - cash"
        )
        other_labour_item = by_variable.get("other labour costs")

        if pension_item and other_labour_item:
            pension_value = _signed_number(
                pension_item.get("answer")
            )
            other_labour_value = _signed_number(
                other_labour_item.get("answer")
            )
            other_fields = _normalize_text(
                " ".join(other_labour_item.get("source_fields") or [])
            )

            if (
                pension_value is not None
                and other_labour_value is not None
                and "pension" in other_fields
                and abs(other_labour_value) > abs(pension_value)
            ):
                adjusted = other_labour_value - pension_value
                other_labour_item["answer"] = _format_signed(adjusted)
                other_labour_item["formula"] = "reconciled residual"
                errors.append(
                    f"Other Labour Costs ({year}) adjusted: "
                    f"{other_labour_item['answer']}"
                )

        general_item = by_variable.get("general costs")
        contractor_item = by_variable.get(
            "3rd party svc's (sub-contr work)"
        )
        lease_item = by_variable.get("operating lease payments")

        if general_item:
            general_value = _signed_number(
                general_item.get("answer")
            )
            raw_fields = general_item.get("source_fields") or []
            fields_text = _normalize_text(" ".join(raw_fields))

            if (
                general_value is not None
                and "other operating expenses" in fields_text
            ):
                gross_total = None
                for source_field in raw_fields:
                    if (
                        "other operating expenses"
                        in _normalize_text(source_field)
                    ):
                        number_match = re.search(
                            r"(\d[\d,.]*)",
                            source_field,
                        )
                        if number_match:
                            gross_total = float(
                                number_match.group(1).replace(",", "")
                            )
                            break

                contractor_value = (
                    _signed_number(contractor_item.get("answer"))
                    if contractor_item else None
                )
                lease_value = (
                    _signed_number(lease_item.get("answer"))
                    if lease_item else None
                )

                already_reduced = (
                    gross_total is not None
                    and abs(abs(general_value) - gross_total) > 5.0
                )

                if not already_reduced:
                    deducted = 0.0
                    extra_sources = []

                    if (
                        contractor_value is not None
                        and abs(general_value) > abs(contractor_value)
                    ):
                        deducted += contractor_value
                        extra_sources.extend(
                            contractor_item.get("source_fields") or []
                        )

                    if (
                        lease_value is not None
                        and abs(general_value - deducted) > abs(lease_value)
                    ):
                        deducted += lease_value
                        extra_sources.extend(
                            lease_item.get("source_fields") or []
                        )

                    if deducted != 0.0:
                        general_item["answer"] = _format_signed(
                            general_value - deducted
                        )
                        general_item["formula"] = "reconciled residual"
                        general_item["source_fields"] = (
                            _format_source_fields(
                                list(raw_fields) + extra_sources,
                                general_item["answer"],
                            )
                        )
                        errors.append(
                            f"General Costs ({year}) adjusted: "
                            f"{general_item['answer']}"
                        )

        finance_cash_item = by_variable.get(
            "income from other finan assets - cash"
        )
        interest_noncash_item = by_variable.get(
            "interest paid - non-cash"
        )

        if finance_cash_item and interest_noncash_item:
            finance_fields = _normalize_text(
                " ".join(
                    finance_cash_item.get("source_fields") or []
                )
            )
            interest_value = _signed_number(
                interest_noncash_item.get("answer")
            )
            interest_blob = _normalize_text(
                " ".join(
                    interest_noncash_item.get("source_fields") or []
                )
                + " "
                + str(
                    interest_noncash_item.get("source_heading") or ""
                )
                + " "
                + str(
                    interest_noncash_item.get("source_text") or ""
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
                _clear_item(interest_noncash_item)
                errors.append(
                    f"Interest Paid - non-cash ({year}) cleared: "
                    "finance expense is already included in the net mapping."
                )

        tax_cash_item = by_variable.get("income tax - cash")
        tax_noncash_item = by_variable.get("income tax - non-cash")

        if tax_cash_item and tax_noncash_item:
            cash_value = _signed_number(tax_cash_item.get("answer"))
            noncash_value = _signed_number(
                tax_noncash_item.get("answer")
            )
            cash_fields = _normalize_text(
                " ".join(tax_cash_item.get("source_fields") or [])
            )

            if (
                cash_value is not None
                and noncash_value is not None
                and "current" not in cash_fields
                and abs(cash_value) > abs(noncash_value)
            ):
                tax_cash_item["answer"] = _format_signed(
                    cash_value - noncash_value
                )
                tax_cash_item["formula"] = "reconciled residual"
                errors.append(
                    f"Income Tax - cash ({year}) adjusted: "
                    f"{tax_cash_item['answer']}"
                )

        forex_gains = by_variable.get("forex gains")
        forex_losses = by_variable.get("forex losses")

        if forex_gains and forex_losses:
            gain_value = _signed_number(forex_gains.get("answer"))
            loss_value = _signed_number(forex_losses.get("answer"))

            if (
                gain_value is not None
                and loss_value is not None
                and abs(loss_value) > abs(gain_value)
            ):
                _clear_item(forex_gains)
                errors.append(
                    f"Forex Gains ({year}) cleared because net Forex "
                    f"Losses ({forex_losses['answer']}) applies."
                )

        post_income_variables = (
            "dividends - share capital",
            "dividends - personal withdrawals",
            "dividends - preferred stock",
            "dividends - member capital",
            "adjustment to retained earnings",
        )

        for variable in post_income_variables:
            item = by_variable.get(variable)
            if not item or item.get("answer") in (None, "", "N/A"):
                continue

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
            metric for metric in excel_data
            if metric.get("worksheet") == "Income_Statement"
        ),
        key=lambda metric: _safe_int(metric.get("row_id"), 0),
    )
    if not rows:
        return

    for year, items in answers_by_year.items():
        by_variable = {
            _normalize_name(item.get("variable")): item
            for item in items
            if item.get("worksheet") == "Income_Statement"
        }

        running = 0.0
        section = 0.0
        section_count = 0
        cumulative = True

        for metric in rows:
            variable = _normalize_name(metric.get("variable"))
            item = by_variable.get(variable)

            if not _is_calculated_subtotal(metric):
                number = (
                    _signed_number(item.get("answer"))
                    if item is not None else None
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
                item["page_number"] = -1
                item["source_fields"] = []
                item["source_text"] = (
                    "Calculated from validated template component rows."
                )
                item["source_link"] = "N/A"
                item["rag_extracted"] = "No"
                errors.append(
                    f"{metric['variable']} ({year}) calculated: "
                    f"{item['answer']}"
                )

            if cumulative:
                running = value

            section = 0.0
            section_count = 0

            if variable == "net income":
                cumulative = False


def _build_deterministic_llm(settings: Any):
    base_llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )
    try:
        return base_llm.bind(temperature=0.0, seed=42)
    except Exception:
        return base_llm.bind(temperature=0.0)


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
    vectorstore: Chroma,
    primary_docs: List[Document],
    structured_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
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
        additional_rules = metric.get("additional_rules") or ""

        query = _build_retrieval_query(
            variable or "",
            worksheet,
            description,
            additional_rules,
        )

        user_metrics = [{
            "worksheet": worksheet,
            "variable": variable,
            "description": description,
            "formula": metric.get("formula"),
            "additional_rules": additional_rules,
        }]
        user_prompt = get_user_prompt(user_metrics)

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
                    additional_rules=additional_rules,
                    w_semantic=w_semantic,
                    w_table=w_table,
                    w_label=w_label,
                    w_section=w_section,
                )
            else:
                docs = [
                    doc for doc in docs[:rerank_top_n]
                    if not _is_company_statement_text(
                        doc.page_content or ""
                    )
                ]

            worksheet_primary_docs = _primary_docs_for_worksheet(
                primary_docs,
                worksheet,
            )
            primary_pages = {
                doc.metadata["page_number"]
                for doc in worksheet_primary_docs
            }

            context_docs = list(worksheet_primary_docs)
            seen = set()

            for doc in docs:
                if _is_company_statement_text(doc.page_content or ""):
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
                        additional_rules=additional_rules,
                    )
                ),
            ]

            response: MultiYearExtractionResponse = (
                structured_llm.invoke(messages)
            )
            errors.extend(response.errors or [])

            for match in response.answers or []:
                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    retrieved_docs=docs,
                    used_amounts=used_amounts,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(
                f"rag_recovery metric '{variable}' error: {exc}"
            )
            logger.exception(
                "RAG recovery failed for %s on %s",
                variable,
                worksheet,
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])
    excel_path = (
        state.get("excel_path")
        or state.get("template_path")
        or state.get("excel_file_path")
    )

    excel_data = _attach_template_rules(
        excel_data,
        excel_path,
    )

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: (
            _safe_int(
                page.get("page_number")
                if page.get("page_number") is not None
                else page.get("page"),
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
    selected_pages = _filter_consolidated_pages(selected_pages)
    errors = list(state.get("errors", []) or [])

    if not selected_pages:
        empty_answers = [
            _empty_answer(metric)
            for metric in excel_data
        ]
        return {
            "original_answers": empty_answers,
            "answers": empty_answers,
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "rag_recovery skipped: no selected_pages"
            ],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]
    answers_by_year = {
        year: [
            _empty_answer(metric)
            for metric in excel_data
        ]
        for year in years
    }
    used_amounts: Dict[Tuple[Any, str], Set[str]] = {}

    to_extract = sorted(
        (
            metric for metric in excel_data
            if not _is_calculated_subtotal(metric)
        ),
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
            str(metric.get("variable") or ""),
        ),
    )

    if not to_extract:
        latest_year = years[0] if years else None
        answers = answers_by_year.get(latest_year, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [
                year for year in years if year is not None
            ],
            "use_rag": False,
            "errors": errors,
        }

    settings = get_settings()
    source_link = (
        settings.sharepoint_link
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )

    chunk_size = _safe_int(settings.rag_chunk_size, 2000)
    chunk_overlap = _safe_int(settings.rag_chunk_overlap, 200)
    top_k = _safe_int(settings.rag_similarity_top_k, 10)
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
    retrieve_k = max(top_k * retrieve_multiplier, 20)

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
        logger.exception("Failed to build RAG index.")
        return {
            "errors": errors + [
                f"Failed to build index: {exc}"
            ],
            "use_rag": False,
        }

    llm = _build_deterministic_llm(settings)
    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )
    )

    primary_docs = _primary_statement_docs(selected_pages)

    _extract_metric_pass(
        metrics=to_extract,
        years=years,
        answers_by_year=answers_by_year,
        used_amounts=used_amounts,
        vectorstore=vectorstore,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    still_missing = [
        metric
        for metric in to_extract
        if all(
            item.get("answer") == "N/A"
            for year_items in answers_by_year.values()
            for item in year_items
            if (
                _normalize_name(item.get("variable"))
                == _normalize_name(metric.get("variable"))
                and _normalize_name(item.get("worksheet"))
                == _normalize_name(metric.get("worksheet"))
            )
        )
    ]

    if still_missing:
        _extract_metric_pass(
            metrics=still_missing,
            years=years,
            answers_by_year=answers_by_year,
            used_amounts=used_amounts,
            vectorstore=vectorstore,
            primary_docs=primary_docs,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            retrieve_k=retrieve_k * 2,
            rerank_top_n=rerank_top_n + 4,
            errors=errors,
        )

    _enforce_income_statement_signs(answers_by_year)
    _reconcile_income_statement_lines(answers_by_year, errors)
    _compute_income_statement_subtotals(
        answers_by_year,
        excel_data,
        errors,
    )

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [
            year for year in years if year is not None
        ],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
