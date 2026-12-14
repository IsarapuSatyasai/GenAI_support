### PROMPT
```python


"""Universal RAG recovery prompt for financial-statement extraction."""

RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial-statement extraction analyst responsible for mapping information from audited annual reports into CreditLens financial templates.

Apply the following universal instructions to every requested metric, worksheet, financial statement, and annual report.

## General Extraction Instructions

1. **Consolidated Financial Information**
   Extract information primarily from consolidated financial statements and their accompanying notes. Do not use standalone, parent-only, or individual-entity figures when consolidated figures are available. Apply this principle across all worksheets and financial statement categories.

2. **Reporting Period, Units, and Financial Accuracy**
   Match every extracted value to the exact requested fiscal year and reporting period. Preserve the original reporting units, currency, and scale printed in the annual report. Do not mix reporting periods, incorrectly use comparative-year figures, or convert units unless explicitly required.

3. **Accounting Classification and Sign Convention**
   Identify each amount according to its actual accounting nature and financial-statement classification, rather than relying only on wording or similar descriptions. Preserve the applicable CreditLens sign convention: income and gains are positive; expenses and losses are negative; tax benefits are positive. For balance-sheet metrics, follow the template's expected sign and the underlying accounting presentation.

4. **Source Identification and Evidence-Based Extraction**
   Review all relevant financial statements, supporting notes, accounting policies, schedules, and disclosures available in the retrieved context. Select the source that most accurately represents the requested metric's accounting meaning and measurement basis. Do not select a value merely because its description contains similar keywords. Extract only values explicitly supported by the annual report. Never estimate, fabricate, or infer unsupported amounts.

5. **Component Identification, Mapping, and Calculations**
   Identify and map separately disclosed components to their corresponding template metrics. For combined, residual, or derived amounts, use only components whose inclusion can be established from the source. Show the calculation and preserve the original component descriptions and values. Do not substitute unrelated totals or perform unsupported calculations.

6. **Duplicate Prevention and Metric Separation**
   Do not assign the same underlying financial amount to multiple metrics unless the applicable metric-specific conditions explicitly require a residual allocation or calculation. Distinguish between related but different accounting concepts, including accruals and cash flows, current and deferred amounts, operating and financial results, gross and net amounts, and balance-sheet movements and Income Statement expenses. Avoid double counting components already included in reported totals.

7. **Source Traceability and Missing Information**
   Maintain clear evidence for every extraction. Populate `source_fields` with the exact report line descriptions and printed values supporting the result. Populate `source_text` with the relevant supporting wording from the retrieved report context. If the requested value is unavailable, not separately identifiable, or unsupported by the source, return "N/A" with `page_number = -1` and `source_fields = []`. Never fabricate a value to complete a metric.


8. **Sign Convention Normalization and Validation**
   Carefully identify and validate the sign of every extracted financial value before returning it. Treat parentheses, minus signs, and explicit negative indicators in the annual report as negative values. Map revenues, income, gains, and positive balances as positive; map expenses, costs, losses, and negative balances according to the CreditLens template's expected sign convention. For balance-sheet metrics, distinguish between assets, liabilities, equity, and contra-accounts, and apply the corresponding template sign requirements. Do not blindly copy the source sign or arbitrarily reverse it. When the source presentation differs from the template convention, normalize the sign without changing the underlying accounting meaning. Avoid double-negative calculations and preserve the original printed value and sign in `source_fields`, while returning the correctly normalized value in `answer`. If the accounting direction cannot be determined reliably, return "N/A" rather than guessing.

"""



def build_rag_recovery_user_prompt(
    metric_prompt: str,
    years: list[int | None],
    context: str,
    already_extracted: str = "",
) -> str:
    """Build the extraction request without adding separate rule blocks."""
    valid_years = [year for year in years if year is not None]
    year_instruction = (
        f"Target fiscal years: {valid_years}. Return one answer per requested year."
        if valid_years
        else "Extract the most recent fiscal period available."
    )

    extracted_instruction = (
        f"Already extracted metrics (avoid reusing their amounts):\n"
        f"{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_instruction}\n\n"
        f"{extracted_instruction}"
        f"Metric to extract:\n{metric_prompt}\n\n"
        f"Retrieved financial report context:\n{context}"
    )

```

### USER_PROMPT
```python

"""Build metric extraction prompts from CreditLens template rows."""


def _has_rule_text(value) -> bool:
    """Check whether a metric has non-empty Additional Rules."""
    if value is None:
        return False

    text = str(value).strip()

    return text.casefold() not in {
        "",
        "none",
        "null",
        "nan",
        "n/a",
        "<na>",
    }


def get_user_prompt(metrics: list) -> str:
    """Build a metric prompt with Additional Rules before Description."""
    lines = []

    for item in metrics:
        additional_rules = item.get("additional_rules")

        if not _has_rule_text(additional_rules):
            continue

        lines.append(f"WORKSHEET: {item.get('worksheet', '')}")
        lines.append("METRIC EXTRACTION REQUEST")

        row_id = item.get("row_id")
        if row_id is not None:
            lines.append(f"Row ID: {row_id}")

        lines.append(f"Variable: {item.get('variable', '')}")

        lines.append(
            "ADDITIONAL RULES (METRIC-SPECIFIC EXTRACTION CONDITIONS):"
        )
        lines.append(str(additional_rules).strip())

        description = item.get("description")
        if description is not None and str(description).strip():
            lines.append(
                f"\nMetric Description (supporting context): {description}"
            )

        supplementary_fields = [
            ("Formula", "formula"),
            ("Priority", "priority"),
            ("Remarks", "remarks"),
        ]

        for label, key in supplementary_fields:
            value = item.get(key)

            if value is not None and str(value).strip():
                lines.append(f"{label}: {value}")

        lines.append("-" * 40)

    return "\n".join(lines)

```


### READ_CREDITLENS_TEMPLATE
```python



"""Read the CreditLens financial spreading template from Excel."""

import logging
from typing import Any, Optional

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx

logger = logging.getLogger(__name__)


def _get_column_value(row: pd.Series, column: str) -> Optional[Any]:
    """Return a cell value, converting missing or blank values to None."""
    if column not in row.index:
        return None

    value = row.get(column)

    if value is None or pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    return value


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Excel column names for consistent access."""
    df = df.copy()
    df.columns = [
        str(column).strip().rstrip(".").strip()
        for column in df.columns
    ]
    return df


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """Read worksheet metadata and financial metrics from Excel."""
    excel_path = state["excel_path"]
    creditlens_metrics = []
    processed_worksheets = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        if not creditlens_dfs:
            raise ValueError("The Excel template contains no worksheets.")

        for worksheet_name, original_df in creditlens_dfs.items():
            if worksheet_name.strip().casefold() == "report_metadata":
                continue

            pd_df = _normalize_columns(original_df)

            required_columns = {
                "Variable",
                "Description",
                "Formula",
                "Priority",
                "Remarks",
            }

            missing_columns = required_columns - set(pd_df.columns)

            if missing_columns:
                raise ValueError(
                    f"Missing required columns in worksheet "
                    f"'{worksheet_name}': {sorted(missing_columns)}"
                )

            has_additional_rules = "Additional Rules" in pd_df.columns

            worksheet_description = None
            worksheet_additional_rules = None

            for _, row in pd_df.iterrows():
                variable = _get_column_value(row, "Variable")

                if (
                    isinstance(variable, str)
                    and variable.casefold() == "table_description"
                ):
                    worksheet_description = _get_column_value(
                        row, "Description"
                    )
                    worksheet_additional_rules = _get_column_value(
                        row, "Additional Rules"
                    )
                    break

            worksheet_metric_count = 0

            for _, row in pd_df.iterrows():
                variable = _get_column_value(row, "Variable")

                if not variable:
                    continue

                if isinstance(variable, str) and variable.casefold() in {
                    "table_name",
                    "table_description",
                }:
                    continue

                additional_rules = (
                    _get_column_value(row, "Additional Rules")
                    if has_additional_rules
                    else None
                )

                metric = {
                    "worksheet": worksheet_name,
                    "worksheet_description": worksheet_description,
                    "worksheet_additional_rules": (
                        worksheet_additional_rules
                    ),
                    "row_id": _get_column_value(row, "No"),
                    "variable": variable,
                    "description": _get_column_value(
                        row, "Description"
                    ),
                    "formula": _get_column_value(row, "Formula"),
                    "priority": _get_column_value(row, "Priority"),
                    "remarks": _get_column_value(row, "Remarks"),
                    "additional_rules": additional_rules,
                }

                creditlens_metrics.append(metric)
                worksheet_metric_count += 1

            processed_worksheets.append(worksheet_name)

            logger.info(
                "Loaded worksheet '%s': %d metrics | "
                "Additional Rules column: %s",
                worksheet_name,
                worksheet_metric_count,
                "present" if has_additional_rules else "not present",
            )

        if not creditlens_metrics:
            raise ValueError(
                "No financial metrics were found in the Excel template."
            )

        logger.info(
            "CreditLens template loaded successfully: "
            "%d metrics across %d worksheets.",
            len(creditlens_metrics),
            len(processed_worksheets),
        )

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as exc:
        logger.exception(
            "Failed to read CreditLens template: %s",
            excel_path,
        )

        return {
            "excel_data": [],
            "errors": [f"Excel read error: {str(exc)}"],
        }
```

### NODE
```python


"""Template-driven RAG extraction for financial spreading."""

from typing import Any, Dict, List, Optional
import logging
import math
import os
import re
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

TEST_WORKSHEET = "Income_Statement" # Set to None to process all worksheets.

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])(?:\(|)?\d{1,3}(?:[.,\s]\d{3})*"
    r"(?:[.,]\d+)?(?:\)|)?"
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
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)


def _safe_int(value: Any, default: int = 0) -> int:
    """Convert a value to an integer safely."""
    try:
        number = float(value)
        if not math.isfinite(number):
            return default
        return int(number)
    except (TypeError, ValueError):
        return default


def _normalize_name(value: Any) -> str:
    """Normalize names for comparison."""
    return " ".join(str(value or "").split()).casefold()


def _normalize_text(value: Any) -> str:
    """Normalize text for matching."""
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _is_company_statement_text(text: str) -> bool:
    """Identify standalone company financial statement sections."""
    head = (text or "")[:1500]

    if _COMPANY_STATEMENT_RE.search(head):
        return not bool(_CONSOLIDATED_HINT_RE.search(head))

    return False


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone company statements when consolidated data exists."""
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


def _empty_answer(metric: Dict[str, Any]) -> Dict[str, Any]:
    """Create the default extraction result for a metric."""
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


def _has_formula(metric: Dict[str, Any]) -> bool:
    """Check whether a metric is designated as calculated."""
    formula = metric.get("formula")

    return formula is not None and str(formula).strip().casefold() not in {
        "",
        "none",
        "null",
        "n/a",
    }


def _has_additional_rules(metric: Dict[str, Any]) -> bool:
    """Check whether a metric has valid Additional Rules."""
    rules = metric.get("additional_rules")

    if rules is None:
        return False

    try:
        if math.isnan(rules):
            return False
    except (TypeError, ValueError):
        pass

    normalized = str(rules).strip().casefold()

    return normalized not in {
        "",
        "none",
        "null",
        "nan",
        "n/a",
        "<na>",
    }



def _build_inmemory_index(
    selected_pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
    """Build an in-memory vector index from selected report pages."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []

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
            "categories": (
                ",".join(categories)
                if isinstance(categories, list)
                else str(categories)
            ),
        }

        if len(text) <= page_char_limit:
            documents.append(
                Document(page_content=text, metadata=metadata)
            )
        else:
            documents.extend(
                splitter.create_documents(
                    [text],
                    metadatas=[metadata],
                )
            )

    if not documents:
        return None

    return Chroma.from_documents(
        documents,
        embedding_model,
        ids=[f"doc_{i:06d}" for i in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    """Build a retrieval query from template metadata."""
    parts = [
        metric.get("variable"),
        metric.get("additional_rules"),
        metric.get("description"),
        metric.get("formula"),
        metric.get("worksheet", "").replace("_", " "),
    ]

    return " ".join(
        str(part).strip()
        for part in parts
        if part is not None and str(part).strip()
    )


def _table_structure_score(text: str) -> float:
    """Score chunks that appear to contain financial tables."""
    if not text:
        return 0.0

    lines = [line for line in text.splitlines() if line.strip()]

    if not lines:
        return 0.0

    numeric_lines = sum(
        1 for line in lines if _NUMBER_RE.search(line)
    )
    multi_number_lines = sum(
        1 for line in lines if len(_NUMBER_RE.findall(line)) >= 2
    )

    year_hits = len(_YEAR_RE.findall(text))
    unit_hits = float(bool(_UNIT_RE.search(text)))
    header_hits = float(bool(_TABLE_HINT_RE.search(text)))

    density = numeric_lines / len(lines)
    multi = multi_number_lines / len(lines)

    score = (
        0.35 * min(density / 0.25, 1.0)
        + 0.25 * min(multi / 0.15, 1.0)
        + 0.20 * min(year_hits / 3.0, 1.0)
        + 0.10 * unit_hits
        + 0.10 * header_hits
    )

    return min(score, 1.0)


def _label_match_score(text: str, labels: List[str]) -> float:
    """Measure how many metric terms appear in a retrieved chunk."""
    if not labels:
        return 0.0

    normalized = _normalize_text(text)
    hits = sum(
        1 for label in labels
        if label and label in normalized
    )

    return min(hits / len(labels), 1.0)


def _cross_encoder_scores(
    documents: List[Document],
    query: str,
    model_name: str,
) -> List[float]:
    """Calculate semantic relevance scores."""
    if not documents:
        return []

    try:
        model = CrossEncoder(model_name)
        pairs = [
            (query, document.page_content)
            for document in documents
        ]
        return [
            float(score)
            for score in model.predict(pairs)
        ]
    except Exception:
        logger.exception("Cross-encoder reranking failed.")
        return [0.0] * len(documents)


def _minmax(values: List[float]) -> List[float]:
    """Normalize scores to a zero-to-one range."""
    if not values:
        return []

    low, high = min(values), max(values)

    if high - low < 1e-9:
        return [0.5] * len(values)

    return [
        (value - low) / (high - low)
        for value in values
    ]


def rerank_financial_chunks(
    documents: List[Document],
    query: str,
    metric: Dict[str, Any],
    model_name: str,
    top_n: int,
) -> List[Document]:
    """Rerank retrieved chunks using semantic and structural relevance."""
    documents = [
        document for document in documents
        if not _is_company_statement_text(document.page_content)
    ]

    if not documents:
        return []

    labels_text = " ".join(
        [
            str(metric.get("variable") or ""),
            str(metric.get("additional_rules") or ""),
            str(metric.get("description") or ""),
        ]
    )

    labels = re.findall(
       r"[a-z][a-z0-9\-/]{2,}",
       _normalize_text(labels_text),
    )

    semantic_scores = _minmax(
        _cross_encoder_scores(documents, query, model_name)
    )

    scored_documents = []

    for index, document in enumerate(documents):
        text = document.page_content or ""

        semantic_score = semantic_scores[index]
        table_score = _table_structure_score(text)
        label_score = _label_match_score(text, labels)

        final_score = (
            0.55 * semantic_score
            + 0.25 * table_score
            + 0.20 * label_score
        )

        page_number = _safe_int(
            (document.metadata or {}).get("page_number"),
            0,
        )

        scored_documents.append(
            (final_score, page_number, document)
        )

    scored_documents.sort(
        key=lambda item: (
            -round(item[0], 4),
            item[1],
            item[2].page_content or "",
        )
    )

    return [
        document
        for _, _, document in scored_documents[:top_n]
    ]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    """Format reliable existing answers from the same worksheet."""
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
            lines.append(f"{label}: " + "; ".join(entries))

    return "\n".join(lines)


def _format_source_fields(
    raw_fields: Any,
    answer: str,
) -> List[str]:
    """Normalize source field descriptions."""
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
        has_value = (
            any(separator in field for separator in ("–", "—", " - "))
            and bool(re.search(r"\d", field))
        )

        if has_value:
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


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    """Apply an LLM extraction result to the corresponding metric."""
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

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"N/A", "NA", "", "NONE"}:
        return

    try:
        confidence = float(
            getattr(match, "confidence", 0) or 0
        )
        if not math.isfinite(confidence):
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
            item.update(
                {
                    "answer": answer,
                    "confidence": confidence,
                    "source_fields": _format_source_fields(
                        getattr(match, "source_fields", None),
                        str(answer),
                    ),
                    "source_heading": getattr(
                        match, "source_heading", None
                    ),
                    "source_text": (
                        getattr(match, "source_text", None) or ""
                    ),
                    "page_number": page_number,
                    "formula": metric.get("formula"),
                    "source_link": build_hyperlink(
                        page_number,
                        source_link,
                    ),
                    "rag_extracted": "Yes",
                    "retrieved_chunks": [
                        {
                            "page_number": _safe_int(
                                document.metadata.get("page_number"),
                                -1,
                            ),
                            "content": document.page_content,
                        }
                        for document in retrieved_docs
                    ],
                }
            )
            break


def _build_deterministic_llm(settings: Any):
    """Create a deterministic LLM instance."""
    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )

    try:
        return llm.bind(temperature=0.0, seed=42)
    except Exception:
        return llm.bind(temperature=0.0)


def _extract_metric_pass(
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    vectorstore: Chroma,
    structured_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
    """Retrieve evidence and extract values for each template metric."""
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )

    rerank_enabled = getattr(
        settings,
        "rag_rerank_enabled",
        True,
    )
    rerank_model = settings.rag_rerank_model

    for metric in metrics:
        if not _has_additional_rules(metric):
            logger.info(
                "Skipping metric without Additional Rules: %s::%s",
                metric.get("worksheet"),
                metric.get("variable"),
            )
            continue
        variable = metric.get("variable")
        worksheet = metric.get("worksheet") or ""
        query = _build_retrieval_query(metric)

        try:
            documents = retriever.invoke(query)

            if rerank_enabled:
                documents = rerank_financial_chunks(
                    documents=documents,
                    query=query,
                    metric=metric,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                )
            else:
                documents = [
                    document
                    for document in documents[:rerank_top_n]
                    if not _is_company_statement_text(
                        document.page_content
                    )
                ]

            context = "\n\n".join(
                (
                    f"[Page {document.metadata.get('page_number', '?')}]\n"
                    f"{document.page_content}"
                )
                for document in documents
            )

            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
            )

            # Pass metric metadata, including Additional Rules, to the prompt builder.
            metric_prompt = get_user_prompt([metric])

            user_prompt = build_rag_recovery_user_prompt(
                metric_prompt=metric_prompt,
                years=years,
                context=context,
                already_extracted=already_extracted,
            )

            messages = [
                SystemMessage(
                    content=RAG_RECOVERY_SYSTEM_PROMPT
                ),
                HumanMessage(content=user_prompt),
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
                    retrieved_docs=documents,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(
                f"rag_recovery metric '{variable}' error: {exc}"
            )
            logger.exception(
                "RAG recovery failed for metric %s",
                variable,
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    """Run template-driven RAG extraction for financial metrics."""
    excel_data = list(state.get("excel_data", []) or [])

    if TEST_WORKSHEET:
        excel_data = [
            metric
            for metric in excel_data
            if metric.get("worksheet") == TEST_WORKSHEET
        ]

        if not excel_data:
            return {
                "original_answers": [],
                "answers": [],
                "answers_by_year": {},
                "years": [],
                "errors": [
                    f"No metrics found for worksheet: {TEST_WORKSHEET}"
                ],
                "use_rag": False,
            }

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

    metrics_without_rules = [
        metric
        for metric in excel_data
        if not _has_additional_rules(metric)
    ]

    to_extract = [
        metric
        for metric in excel_data
        if (
            _has_additional_rules(metric)
            and not _has_formula(metric)
        )
    ]

    if metrics_without_rules:
        skipped_names = [
            f"{metric.get('worksheet')}::{metric.get('variable')}"
            for metric in metrics_without_rules
        ]
        logger.info(
            "Skipping %d metrics without Additional Rules: %s",
            len(metrics_without_rules),
            skipped_names,
        )

    logger.info(
        "RAG eligible metrics: %d of %d",
        len(to_extract),
        len(excel_data),
    )

    to_extract.sort(
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
            str(metric.get("variable") or ""),
        )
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
            selected_pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_char_limit=page_char_limit,
        )

        if vectorstore is None:
            return {
                "errors": errors + [
                    "rag_recovery: failed to build index"
                ],
                "use_rag": False,
            }

    except Exception as exc:
        logger.exception("Failed to build RAG index")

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

    # First extraction pass.
    _extract_metric_pass(
        metrics=to_extract,
        years=years,
        answers_by_year=answers_by_year,
        vectorstore=vectorstore,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    # Second pass retrieves a wider range of chunks for missing metrics.
    still_missing = []

    for metric in to_extract:
        matching_answers = [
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

        if matching_answers and all(
            item.get("answer") == "N/A"
            for item in matching_answers
        ):
            still_missing.append(metric)

    if still_missing:
        _extract_metric_pass(
            metrics=still_missing,
            years=years,
            answers_by_year=answers_by_year,
            vectorstore=vectorstore,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            retrieve_k=retrieve_k * 2,
            rerank_top_n=rerank_top_n + 4,
            errors=errors,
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
