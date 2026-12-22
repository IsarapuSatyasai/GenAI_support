### RAG RECOVERY PROMPT
```python

"""Generic RAG recovery prompts for financial spreading extraction."""

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """
You are a senior financial spreading analyst responsible for identifying
financial information from reports and preparing structured financial
metric results.

The financial spreading template provides the metric-specific guidance.
Use the supplied report context to identify and verify the information
required for each requested metric, regardless of its worksheet.

## 1. Template Instructions

- Treat Variable as the requested financial metric.
- Treat Description as the primary source of metric-specific guidance.
- Use Description to understand the metric's meaning, relevant source
  sections, accounting classification, terminology, inclusion criteria
  and exclusions.
- Use Formula to understand calculation requirements, where applicable.
- Follow Priority and Remarks when relevant.
- Do not introduce assumptions that conflict with the template.
- Use Description to guide source identification, not as evidence
  that a reported amount exists.

## 2. Source Selection

- Use the supplied financial report as the source of truth.
- Select information based on accounting meaning, reporting scope
  and measurement basis, not wording similarity alone.
- Identify the appropriate financial statement, supporting note,
  schedule or disclosure for the requested metric.
- Use consolidated or standalone information according to the
  reporting scope specified by the template.
- Distinguish reported balances, period movements, income,
  expenses, cash flows, ratios and non-financial quantities.
- Distinguish accrual-based amounts from cash receipts and payments.
- Do not substitute a related but different financial item.
- Review supporting disclosures when they provide more specific
  information than the primary statement.

## 3. Reporting Periods and Units

- Identify each requested reporting period independently.
- Match every value to the correct reporting period.
- Distinguish annual, interim, quarterly and comparative figures.
- Preserve the reported units, scale and measurement basis.
- Do not combine values expressed in incompatible units.
- Do not use one reporting period to fill another.

## 4. Sign and Numerical Conventions

- Follow the sign convention specified by the metric Description
  or Formula.
- Preserve the economic direction of reported amounts.
- Apply appropriate signs to income, expenses, gains, losses,
  assets, liabilities, cash flows and other financial measures.
- Preserve reported precision and units where possible.
- Do not change signs merely because the source uses a different
  presentation format.

## 5. Components and Calculations

- Determine whether the metric requires a reported value
  or a calculation using its Description and Formula.
- Verify all required components before calculating a combined
  or residual amount.
- Do not calculate using incomplete or unsupported components.
- Do not replace a reported value with a calculated value unless
  the template requires it.
- Leave explicitly calculation-only metrics to the calculation engine.
- Avoid double-counting underlying components.
- Identical numerical values may legitimately support different
  metrics when their definitions and source evidence justify it.

## 6. Evidence and Validation

- Use only information supported by the supplied report.
- Review relevant statements, schedules and supporting disclosures
  before selecting a value.
- Populate source_fields with exact source descriptions
  and corresponding reported values.
- For combined amounts, include individual components
  and calculations in source_fields.
- Populate source_text and source_heading with relevant evidence.
- Provide the PDF page number supporting the selected value.
- Verify the metric definition, source classification, reporting
  period, units, sign and supporting evidence.
- Do not fabricate values, source descriptions or page numbers.

## 7. Missing or Ambiguous Information

- Return N/A when the requested value cannot be reliably identified
  or the required evidence is unavailable.
- Do not assume missing information is zero.
- Do not infer missing components from unrelated disclosures.
- Do not manufacture calculations from incomplete evidence.
- For N/A results, use page_number = -1 and source_fields = [].

## 8. Output Requirements

- Follow the required structured response schema.
- Return one result for each requested reporting period.
- Return only the requested metric.
- Ensure the answer, reporting period and supporting evidence
  are consistent.
"""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    metric: Optional[Dict[str, Any]] = None,
) -> str:
    """Build the user prompt for one financial metric."""

    metric = metric or {}
    worksheet = worksheet or str(metric.get("worksheet") or "")

    valid_years = [year for year in years if year is not None]
    year_instruction = (
        f"Target reporting periods: {valid_years}\n"
        "Return one result for each requested period."
        if valid_years
        else "Use the most recent reporting period in the supplied context."
    )

    metric_details = user_prompt.strip()
    if not metric_details:
        variable = str(metric.get("variable") or "").strip()
        metric_details = (
            f"Worksheet: {worksheet}\n"
            f"Variable: {variable}"
        )

        description = str(metric.get("description") or "").strip()
        formula = str(metric.get("formula") or "").strip()

        if description:
            metric_details += f"\nDescription: {description}"
        if formula:
            metric_details += f"\nFormula: {formula}"

    priority = metric.get("priority") or metric.get("Priority")
    if priority is not None and str(priority).strip():
        metric_details += f"\nPriority: {str(priority).strip()}"

    remarks = str(metric.get("remarks") or "").strip()
    if remarks:
        metric_details += f"\nRemarks: {remarks}"

    extracted_block = ""
    if already_extracted.strip():
        extracted_block = (
            "\nPreviously extracted amounts for checking possible "
            "component overlap:\n"
            f"{already_extracted.strip()}\n"
            "Do not reject a value solely because it appears in "
            "another metric. Verify actual component overlap.\n"
        )

    return f"""
TASK
Identify the requested financial metric using the template guidance
and supplied financial report context.

REPORTING PERIODS
{year_instruction}

WORKSHEET
{worksheet}

TARGET METRIC
{metric_details}

DESCRIPTION GUIDANCE
Use the metric Description as the primary guide for identifying
the appropriate financial information, source sections, supporting
disclosures and accounting classifications.

Use the Formula to understand calculation requirements.
Do not treat template descriptions or formulas as evidence
of reported values.

{extracted_block}

FINANCIAL REPORT CONTEXT
{context}

INSTRUCTIONS
- Return only the requested metric.
- Select information based on its accounting meaning and source evidence.
- Match values to the correct reporting periods and units.
- Follow the applicable sign convention.
- Verify all required components before calculating.
- Avoid unrelated or duplicated components.
- Provide source_fields, source_text and source_heading.
- Provide the supporting PDF page number.
- Return N/A when the value is unsupported, unavailable
  or ambiguous.
- For N/A, use page_number = -1 and source_fields = [].
"""
```

### USER_PROMPT
```python

"""Build dynamic user prompts for financial metric extraction."""

from typing import Any, Dict, List


def get_user_prompt(metrics: List[Dict[str, Any]]) -> str:
    """Format metric details for the RAG recovery prompt."""

    if not metrics:
        return ""

    prompt_sections = []

    for metric in metrics:
        worksheet = str(metric.get("worksheet") or "").strip()
        variable = str(metric.get("variable") or "").strip()
        description = str(metric.get("description") or "").strip()
        formula = str(metric.get("formula") or "").strip()

        section = [
            f"Worksheet: {worksheet}",
            f"Variable: {variable}",
        ]

        if description:
            section.append(f"Description: {description}")

        if formula:
            section.append(f"Formula: {formula}")

        prompt_sections.append("\n".join(section))

    return "\n\n".join(prompt_sections)

```

### READ_CREDITLENS TEMPLATE
```python

"""Read CreditLens template metrics and extraction guidance."""

from typing import Any, Optional

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def _get_cell_value(row: pd.Series, column: str) -> Optional[Any]:
    """Return a normalized Excel cell value."""

    value = row.get(column)

    if value is None or pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    return value


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """Read metric definitions and instructions from the template."""

    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, dataframe in creditlens_dfs.items():
            dataframe.columns = [
                str(column).strip() for column in dataframe.columns
            ]

            for _, row in dataframe.iterrows():
                variable = _get_cell_value(row, "Variable")

                if not variable or str(variable).strip().casefold() in {
                    "table_name",
                    "table_description",
                }:
                    continue

                metric = {
                    "worksheet": worksheet_name,
                    "row_id": _get_cell_value(row, "No"),
                    "variable": str(variable).strip(),
                    "description": _get_cell_value(row, "Description"),
                    "formula": _get_cell_value(row, "Formula"),
                    "priority": _get_cell_value(row, "Priority"),
                    "remarks": _get_cell_value(row, "Remarks"),
                }

                creditlens_metrics.append(metric)

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as exc:
        return {
            "excel_data": [],
            "errors": [f"Excel read error: {str(exc)}"],
        }

```

### RAG_RECOVERY_NODE
```python
from typing import Any, Dict, List, Optional, Tuple
import logging
import math
import os
import re
import unicodedata
from functools import lru_cache
from uuid import uuid4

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

TEST_WORKSHEET = "Income_Statement"  # Set to None to run all worksheets.

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])(?:\()?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?(?:\))?"
)
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|\bcompany\s+financial\s+statements?\b|"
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
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|notes?\s+to\s+the\s+"
    r"(?:consolidated\s+)?financial\s+statements)",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?)\b",
    re.IGNORECASE,
)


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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value or 0.0)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    return build_hyperlink(_safe_int(page_number, -1), source_link)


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


def _format_source_fields(raw_fields: Any, answer: str) -> List[str]:
    fields = [str(field).strip() for field in (raw_fields or []) if str(field).strip()]
    if not fields:
        return []

    answer_text = str(answer or "").strip()
    formatted = []
    for field in fields:
        has_value = any(separator in field for separator in ("–", "—", " - "))
        if has_value and re.search(r"\d", field):
            formatted.append(field)
        elif answer_text and answer_text.upper() not in {"N/A", "NA", "NONE"} and len(fields) == 1:
            formatted.append(f"{field} – {answer_text}")
        else:
            formatted.append(field)
    return formatted


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        _COMPANY_STATEMENT_RE.search(head)
        and not _CONSOLIDATED_HINT_RE.search(head)
    )


def _filter_consolidated_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Exclude standalone company statements and their subsequent note sections."""
    has_consolidated = any(
        _CONSOLIDATED_HINT_RE.search(
            (page.get("text") or page.get("content") or page.get("page_content") or "")[:1500]
        )
        for page in pages
    )

    if not has_consolidated:
        return [
            page for page in pages
            if not _is_company_statement_text(
                page.get("text") or page.get("content") or page.get("page_content") or ""
            )
        ]

    filtered = []
    in_company_section = False
    for page in pages:
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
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


def _primary_statement_docs(pages: List[Dict[str, Any]]) -> List[Document]:
    title = re.compile(
        r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
        r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
        r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|balance\s+sheets?)\b",
        re.IGNORECASE,
    )
    docs = []
    seen = set()

    for page in pages:
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
        if _is_company_statement_text(text):
            continue

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        raw_page = page.get("page_number")
        if raw_page is None:
            raw_page = page.get("page")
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
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
        if not text.strip() or _is_company_statement_text(text):
            continue

        raw_page = page.get("page_number")
        if raw_page is None:
            raw_page = page.get("page")
        page_number = _safe_int(raw_page, -1)
        categories = page.get("categories") or []
        metadata = {
            "page_number": page_number,
            "is_company": False,
            "categories": ",".join(categories)
            if isinstance(categories, list)
            else str(categories),
        }

        if len(text) <= page_char_limit:
            docs.append(Document(page_content=text, metadata=metadata))
        else:
            docs.extend(splitter.create_documents([text], metadatas=[metadata]))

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
    formula: str = "",
    remarks: str = "",
) -> List[str]:
    source = " ".join((variable, description, formula, remarks))
    terms = re.findall(r"[a-z][a-z0-9&'/-]{2,}", _normalize_text(source))
    stop_words = {
        "the", "and", "for", "from", "with", "this", "that", "when",
        "where", "which", "into", "only", "must", "should", "their",
        "them", "then", "than", "amount", "amounts", "reported", "reporting",
        "period", "periods", "metric", "value", "values", "source",
        "sources", "financial", "information", "relevant", "identify",
        "identified", "use", "used", "using", "include", "including",
        "exclude", "excluding", "return", "unless", "applicable",
    }
    unique_terms = list(dict.fromkeys(term for term in terms if term not in stop_words))
    return unique_terms[:40]


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    variable = str(metric.get("variable") or "").replace("_", " ").strip()
    worksheet = str(metric.get("worksheet") or "").replace("_", " ").strip()
    description = str(metric.get("description") or "").strip()
    formula = str(metric.get("formula") or "").strip()
    remarks = str(metric.get("remarks") or "").strip()

    parts = [variable, worksheet]
    if description:
        parts.append(description[:1800])
    if formula:
        parts.append(f"Formula: {formula}")
    if remarks:
        parts.append(f"Remarks: {remarks}")
    return " ".join(part for part in parts if part)


def _table_structure_score(text: str) -> float:
    if not text:
        return 0.0

    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0

    numeric_lines = sum(1 for line in lines if _NUMBER_RE.search(line))
    multi_number_lines = sum(
        1 for line in lines if len(_NUMBER_RE.findall(line)) >= 2
    )
    year_hits = len(_YEAR_RE.findall(text))
    unit_hits = 1.0 if _UNIT_RE.search(text) else 0.0
    header_hits = 1.0 if _TABLE_HINT_RE.search(text) else 0.0
    density = numeric_lines / len(lines)
    multi = multi_number_lines / len(lines)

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
    hits = sum(1 for label in labels if label in normalized)
    return min(hits / min(len(labels), 8), 1.0)


def _cross_encoder_scores(
    docs: List[Document],
    query: str,
    model_name: str,
) -> List[float]:
    if not docs:
        return []
    try:
        model = _reranker(model_name)
        scores = model.predict([(query, doc.page_content) for doc in docs])
        return [float(score) for score in scores]
    except Exception:
        logger.exception("cross-encoder rerank failed; falling back to zeros")
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-9:
        return [0.5 for _ in values]
    return [(value - low) / (high - low) for value in values]


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def rerank_financial_chunks(
    docs: List[Document],
    query: str,
    *,
    variable: str,
    description: str,
    formula: str,
    remarks: str,
    model_name: str,
    top_n: int,
    w_semantic: float = 0.65,
    w_table: float = 0.15,
    w_label: float = 0.20,
) -> List[Document]:
    docs = [
        doc for doc in docs
        if not _is_company_statement_text(doc.page_content or "")
    ]
    if not docs:
        return []

    labels = _label_terms(variable, description, formula, remarks)
    semantic = _minmax(_cross_encoder_scores(docs, query, model_name))
    scored = []

    for index, doc in enumerate(docs):
        score = (
            w_semantic * semantic[index]
            + w_table * _table_structure_score(doc.page_content or "")
            + w_label * _label_match_score(doc.page_content or "", labels)
        )
        page_number = _safe_int((doc.metadata or {}).get("page_number"), 0)
        scored.append((score, page_number, doc))

    scored.sort(
        key=lambda item: (
            -round(item[0], 4),
            item[1],
            item[2].page_content or "",
        )
    )
    return [doc for _, _, doc in scored[:top_n]]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []
    for year, items in answers_by_year.items():
        entries = []
        for item in items:
            if (
                item.get("worksheet") != worksheet
                or item.get("answer") in (None, "", "N/A")
                or _safe_float(item.get("confidence")) < 0.85
            ):
                continue
            entries.append(f"{item.get('variable')}={item.get('answer')}")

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
    source_link: str,
) -> None:
    match_variable = getattr(match, "variable", None)
    match_worksheet = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)
    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return
    if _normalize_name(match_variable) != _normalize_name(metric.get("variable")):
        return
    if _normalize_name(match_worksheet) != _normalize_name(metric.get("worksheet")):
        return

    answer = normalize_answer_sign(str(getattr(match, "answer", "") or "").strip())
    if str(answer).upper() in {"N/A", "NA", "", "NONE"}:
        return

    confidence = _safe_float(getattr(match, "confidence", 0.0))
    page_number = _safe_int(getattr(match, "page_number", -1), -1)

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable")) == _normalize_name(match_variable)
            and _normalize_name(item.get("worksheet")) == _normalize_name(match_worksheet)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = answer
            item["confidence"] = confidence
            item["source_fields"] = _format_source_fields(
                getattr(match, "source_fields", None),
                str(answer),
            )
            item["source_heading"] = getattr(match, "source_heading", None)
            item["source_text"] = getattr(match, "source_text", None) or ""
            item["page_number"] = page_number
            item["formula"] = metric.get("formula")
            item["source_link"] = _safe_hyperlink(page_number, source_link)
            item["rag_extracted"] = "Yes"
            item["retrieved_chunks"] = [
                {
                    "page_number": _safe_int(
                        doc.metadata.get("page_number"), -1
                    ),
                    "content": doc.page_content,
                }
                for doc in retrieved_docs
            ]
            break


def _build_deterministic_llm(settings: Any):
    base_llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )
    try:
        return base_llm.bind(temperature=0.0, seed=42)
    except Exception:
        return base_llm.bind(temperature=0.0)


def _metric_missing_years(
    metric: Dict[str, Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> List[Any]:
    missing_years = []
    metric_variable = _normalize_name(metric.get("variable"))
    metric_worksheet = _normalize_name(metric.get("worksheet"))

    for year, items in answers_by_year.items():
        matching = next(
            (
                item for item in items
                if _normalize_name(item.get("variable")) == metric_variable
                and _normalize_name(item.get("worksheet")) == metric_worksheet
            ),
            None,
        )
        if matching is None or str(matching.get("answer") or "").upper() in {
            "", "N/A", "NA", "NONE"
        }:
            missing_years.append(year)
    return missing_years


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
    retry_years_by_metric: Optional[Dict[Tuple[str, str], List[Any]]] = None,
) -> None:
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_model = settings.rag_rerank_model
    w_semantic = float(getattr(settings, "rag_rerank_w_semantic", 0.65))
    w_table = float(getattr(settings, "rag_rerank_w_table", 0.15))
    w_label = float(getattr(settings, "rag_rerank_w_label", 0.20))
    retriever = vectorstore.as_retriever(search_kwargs={"k": retrieve_k})

    for metric in metrics:
        variable = metric.get("variable") or ""
        description = metric.get("description") or ""
        formula = metric.get("formula") or ""
        remarks = metric.get("remarks") or ""
        worksheet = metric.get("worksheet") or ""
        metric_key = (str(worksheet), str(variable))
        metric_years = (
            retry_years_by_metric.get(metric_key, years)
            if retry_years_by_metric is not None
            else years
        )
        query = _build_retrieval_query(metric)
        user_prompt = get_user_prompt([metric])

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = rerank_financial_chunks(
                    docs,
                    query,
                    variable=variable,
                    description=description,
                    formula=formula,
                    remarks=remarks,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                    w_semantic=w_semantic,
                    w_table=w_table,
                    w_label=w_label,
                )
            else:
                docs = [
                    doc for doc in docs[:rerank_top_n]
                    if not _is_company_statement_text(doc.page_content or "")
                ]

            context_docs: List[Document] = list(primary_docs)
            primary_pages = {
                doc.metadata["page_number"] for doc in primary_docs
            }
            seen = set()
            for doc in docs:
                if _is_company_statement_text(doc.page_content or ""):
                    continue
                key = (doc.metadata.get("page_number"), doc.page_content)
                if key[0] in primary_pages or key in seen:
                    continue
                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', '?')}]\n{doc.page_content}"
                for doc in context_docs
            )
            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
            )

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(
                        user_prompt=user_prompt,
                        years=metric_years,
                        context=context,
                        worksheet=worksheet,
                        already_extracted=already_extracted,
                        metric=metric,
                    )
                ),
            ]
            response: MultiYearExtractionResponse = structured_llm.invoke(messages)
            errors.extend(response.errors or [])

            for match in response.answers or []:
                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=metric_years,
                    retrieved_docs=docs,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(f"rag_recovery metric '{variable}' error: {exc}")
            logger.exception("rag_recovery failed for %s", variable)


def rag_recovery(state: FinancialGraphState) -> dict:
    template_data = list(state.get("excel_data", []) or [])
    if TEST_WORKSHEET:
        template_data = [
            item for item in template_data
            if item.get("worksheet") == TEST_WORKSHEET
        ]

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number")
            if page.get("page_number") is not None
            else page.get("page"),
            0,
        ),
        reverse=True,
    )
    selected_pages = _filter_consolidated_pages(selected_pages[::-1])[::-1]
    errors = list(state.get("errors", []) or [])

    excel_data = [
        item for item in template_data
        if item.get("variable")
        and item.get("variable") not in {"table_name", "table_description"}
    ]

    if not selected_pages:
        empty = [_empty_answer(metric) for metric in excel_data]
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["rag_recovery skipped: no selected_pages"],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]
    answers_by_year: Dict[Any, List[Dict[str, Any]]] = {
        year: [_empty_answer(metric) for metric in excel_data]
        for year in years
    }

    to_extract = sorted(
        excel_data,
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
            "years": [year for year in years if year is not None],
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
    rerank_top_n = max(_safe_int(settings.rag_rerank_top_n, 8), 8)
    retrieve_mult = max(
        _safe_int(getattr(settings, "rag_retrieve_multiplier", 1), 1),
        1,
    )
    retrieve_k = max(top_k * retrieve_mult, 20)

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
                "errors": errors + ["rag_recovery: failed to build index"],
                "use_rag": False,
            }
    except Exception as exc:
        return {
            "errors": errors + [f"Failed to build index: {exc}"],
            "use_rag": False,
        }

    llm = _build_deterministic_llm(settings)
    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )
    primary_docs = _primary_statement_docs(selected_pages)

    _extract_metric_pass(
        metrics=to_extract,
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

    still_missing = []
    retry_years_by_metric: Dict[Tuple[str, str], List[Any]] = {}
    for metric in to_extract:
        missing_years = _metric_missing_years(metric, answers_by_year)
        if missing_years:
            still_missing.append(metric)
            key = (
                str(metric.get("worksheet") or ""),
                str(metric.get("variable") or ""),
            )
            retry_years_by_metric[key] = missing_years

    if still_missing:
        _extract_metric_pass(
            metrics=still_missing,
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
            retry_years_by_metric=retry_years_by_metric,
        )

    latest = years[0] if years else None
    answers = answers_by_year.get(latest, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
