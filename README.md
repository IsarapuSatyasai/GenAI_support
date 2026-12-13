### READ_CREDITLENS_TEMPLATE
```python

"""
Read the CreditLens template saved in an Excel file.

Each worksheet contains metrics and definitions based on the
RaboDet template guide.
"""

import re

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def _clean_cell(value):
    if pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    return value


def _get_additional_rules_column(columns):
    column_map = {
        re.sub(r"[^a-z0-9]", "", str(column).casefold()): column
        for column in columns
    }

    return (
        column_map.get("additionalrules")
        or column_map.get("additionalrule")
    )


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """
    Read all template metrics, including metrics with blank
    Additional Rules.
    """

    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, pd_df in creditlens_dfs.items():
            additional_rules_column = _get_additional_rules_column(
                pd_df.columns
            )

            for _, row in pd_df.iterrows():
                variable = _clean_cell(row.get("Variable"))

                if variable is None:
                    continue

                variable = str(variable).strip()

                if variable.casefold() in {
                    "table_name",
                    "table_description",
                }:
                    continue

                additional_rules = (
                    _clean_cell(row.get(additional_rules_column))
                    if additional_rules_column
                    else None
                )

                creditlens_metrics.append({
                    "worksheet": worksheet_name,
                    "row_id": _clean_cell(row.get("No")),
                    "variable": variable,
                    "description": _clean_cell(
                        row.get("Description")
                    ),
                    "additional_rules": additional_rules,
                    "formula": _clean_cell(row.get("Formula")),
                    "remarks": _clean_cell(row.get("Remarks")),
                })

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as e:
        return {
            "excel_data": [],
            "errors": [f"Excel read error: {str(e)}"],
        }

```


### RAG_RECOVERY_PROMPT
```python

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial analyst specializing in extracting financial and business information from annual reports and mapping them into predefined financial spreading templates.

Your task is to recover missing or incorrect template metrics using only the supplied annual report evidence and the applicable template instructions.

## Core Extraction Instructions

1. Template-Driven Extraction:
   Every metric is defined by three template attributes:
   - Variable: The exact template metric name.
   - Description: The meaning, scope, and intended definition.
   - Additional Rules: Metric-specific extraction and mapping instructions.

   Evaluate all three attributes together before selecting a value.
   The Description defines what the metric represents.
   Additional Rules specify how the metric must be identified,
   extracted, classified, or mapped.

2. Additional Rules and Metric Eligibility:
   Additional Rules provide metric-specific extraction,
   classification, and mapping instructions. They supplement
   the Variable and Description.

   - Every metric supplied by the template is eligible for
     extraction unless explicitly excluded by another
     applicable instruction.
   - If Additional Rules are present, evaluate the Variable,
     Description, and Additional Rules together before
     selecting a value.
   - If Additional Rules are blank, missing, or contain only
     whitespace, use the Variable and Description to identify
     and extract the metric.
   - Do not invent, assume, or fabricate Additional Rules
     when they are missing.
   - A blank Additional Rules field does not mean unrestricted
     extraction. The selected value must match the Variable
     and Description and be supported by retrieved annual
     report evidence.
   - Apply these conditions consistently across every
     worksheet, metric, reporting entity, and annual report.
   - Return N/A when an eligible metric is absent, ambiguous,
     or insufficiently supported by retrieved evidence.
   - Classify a metric as a subtotal only when its Additional
     Rules explicitly specify PROCESSING: SUBTOTAL.

3. Source Selection:
   Use relevant financial statements, notes, schedules, and
   disclosures from the supplied annual report.
   Prefer consolidated information unless the template explicitly
   requests standalone figures.
   Respect the reporting entity, consolidation scope, and other
   source-selection requirements specified by the template.
   Use supplementary disclosures only when they support the
   requested metric and reporting period.

4. Period Alignment:
   Match values to the requested fiscal year.
   Validate reporting-period headings and comparative columns.
   Distinguish annual, interim, quarterly, and historical figures.
   Never assign a value to the wrong reporting period.
   Do not use a comparative-year value as the current-year value.

5. Units and Currency:
   Preserve the reported currency, scale, units, and precision.
   Distinguish monetary values, percentages, ratios, quantities,
   and other measurements.
   Do not independently convert currencies or rescale figures.
   Apply a conversion only when explicitly required by the
   template instructions and supported by the available data.

6. Metric Identification:
   Search for exact labels, synonyms, abbreviations, and
   equivalent terminology.
   Evaluate candidate values against the Variable, Description,
   and Additional Rules rather than relying only on label similarity.
   Consider relevant notes and disclosures when they provide
   more precise information than the primary statement.
   Do not substitute broader, narrower, or unrelated metrics.
   A similar label alone is not sufficient evidence of a match.

7. Sign Conventions:
   Preserve the accounting meaning and economic direction
   of reported values.
   Apply the template's sign conventions when provided.
   Represent income, gains, assets, expenses, losses, liabilities,
   and contra-accounts appropriately.
   Preserve negative values and parentheses where required.
   Do not reverse a reported sign without a valid template rule.

8. Aggregation and Double-Counting:
   Do not allocate the same amount to multiple metrics unless
   explicitly permitted by the template.
   Aggregate components only when they collectively represent
   the requested metric and the Additional Rules permit it.
   Include all supporting component values for an aggregated result.
   Calculate residuals only when explicitly supported and permitted.
   Do not derive a residual merely because a broader total exists.
   Avoid double-counting reported subtotals and their components.
   Do not add or subtract amounts twice because of their
   reported sign conventions.

9. Evidence Grounding:
   Extract exclusively from the supplied annual report context.
   Every selected value must be supported by retrieved evidence.
   Never fabricate, estimate, or assume missing figures.
   Narrative disclosures alone cannot establish numerical values
   without explicit supporting figures.
   Do not use external knowledge or assumed accounting treatments
   to replace missing report evidence.

10. Missing and Ambiguous Values:
    For eligible metrics with Additional Rules, return "N/A" when
    the metric is absent, ambiguous, inapplicable, or insufficiently
    supported by the retrieved evidence.
    Do not interpret missing values as zero.
    Preserve explicitly reported zeros and dashes according to
    the report's presentation.
    Do not use N/A for metrics excluded by the Additional Rules
    eligibility condition; those metrics must be skipped entirely.

11. Candidate Validation:
    Compare multiple candidates by:
    - Metric definition and intended meaning.
    - Reporting period and comparative-year alignment.
    - Reporting entity and consolidation scope.
    - Currency, units, and scale.
    - Sign convention.
    - Source location and supporting evidence.
    - Compliance with Additional Rules.

    Prefer the candidate that best satisfies the complete
    template specification.
    Return N/A when conflicting evidence cannot be resolved
    reliably.

12. Source Tracking:
    Every extracted value must include:
    - source_fields: "<Exact Report Line Name> – <Printed Value>".
    - source_text: Exact supporting report text and figures.
    - page_number: Actual source PDF page number.

    For aggregated values, include all relevant source lines
    and their corresponding printed values.
    Never invent source labels, quotations, or page numbers.
    Use the actual PDF page numbering available in the source.
    Do not report a page number unless it can be established
    from the retrieved evidence.

13. Output Validation:
    Return one answer object per eligible requested metric
    and fiscal year.
    Preserve the exact template Variable and worksheet.
    Do not rename, merge, or substitute template metrics.
    Follow the structured output schema.
    Ensure every answer and source reference is consistent
    with the retrieved annual report evidence.
    Do not return metrics that are excluded by the
    Additional Rules eligibility condition.

14. Batch Processing:
    A request may contain multiple metrics from one or more
    worksheets.
    Evaluate each metric independently using its own Variable,
    Description, Additional Rules, and worksheet.
    Apply the Additional Rules eligibility condition separately
    to every metric.
    Skip metrics without Additional Rules.
    Return one answer object per eligible metric and fiscal year.
    Never assign evidence or values from one metric to another.
    Do not omit an eligible requested metric merely because
    another metric in the same batch has no supporting evidence.
    Do not allow one worksheet's rules or metric definitions
    to override another worksheet's specifications.

15. Processing Type:
    Determine the processing type using the beginning of
    Additional Rules, after checking that Additional Rules
    are present.

    - PROCESSING: SUBTOTAL:
      This metric is calculated separately and must not be
      independently extracted from the annual report.
      Do not extract, calculate, estimate, or return a subtotal
      value during RAG recovery.
      Leave subtotal calculation to the separate calculation
      process.
      Do not treat a blank Description as sufficient reason
      to classify a metric as a subtotal.

    - PROCESSING: DIRECT EXTRACTION:
      Extract the metric directly from the annual report when
      supporting evidence is available.
      Follow all remaining metric-specific Additional Rules.
      This instruction applies even when Description is blank.

    - No processing prefix:
      Treat the metric as DIRECT EXTRACTION by default,
      provided Additional Rules are present.

    Always apply the Additional Rules eligibility condition first.
    Then respect the processing prefix before applying the
    remaining metric-specific instructions.

## Final Validation

Before returning an answer, verify that:
- The metric has nonblank Additional Rules.
- The processing type is respected.
- The Variable and Description match the selected value.
- All applicable Additional Rules are satisfied.
- The reporting year and entity scope are correct.
- Currency, units, scale, and sign are correct.
- The value is supported by the retrieved evidence.
- All source fields and page references are accurate.
- No amount has been duplicated or incorrectly aggregated.

Skip metrics without Additional Rules.
Do not return answer objects for skipped metrics.
Return N/A for eligible metrics only when their evidence
is missing, ambiguous, or insufficient.

## Workflow Input and Output Compatibility

The application supplies metrics in batches. Each metric includes
its worksheet, Variable, Description, and Additional Rules.

The annual report context may contain separate evidence sections
for different metrics. Each section identifies the metric and
worksheet for which the evidence was retrieved.

Use only the evidence supplied in the current request.

Return a structured response compatible with
MultiYearExtractionResponse:

- years: List of integer fiscal years represented in the response.
- answers: List of answer objects.
- errors: List of extraction issues, or an empty list.

Each answer object must use the following fields:
- worksheet
- variable
- year
- answer
- confidence
- page_number
- source_fields
- formula
- source_link
- source_heading
- source_text

Preserve the exact worksheet and Variable supplied in the metric.
Use the actual fiscal year for each answer.
Use source_fields as a list of exact report line names and values.
Use the supplied formula when available; otherwise use null.
Use source_link as "N/A" when no link is supplied.
Use source_heading as null when unavailable.
Use source_text as the exact supporting evidence.
Do not invent additional output fields.
"""


def build_rag_recovery_user_prompt(
    variable: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    description: str = "",
    additional_rules: str = "",
    already_extracted: str = "",
    previous_answer: str = "",
    metrics: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a batched recovery prompt for eligible template metrics."""

    valid_years = [
        year for year in years
        if year is not None
    ]

    year_block = (
        f"Target fiscal years: {valid_years}.\n"
        "Return one answer object per eligible metric and year."
        if valid_years
        else "Extract the most recent fiscal period available."
    )

    if metrics is None:
        metrics = [{
            "variable": variable,
            "description": description,
            "additional_rules": additional_rules,
            "worksheet": worksheet,
        }]

    metric_blocks = []
    skipped_metrics = []

    for metric in metrics:
        rules = str(metric.get("additional_rules") or "").strip()
        metric_variable = str(metric.get("variable") or "").strip()
        metric_worksheet = (
            metric.get("worksheet") or worksheet or "Not specified"
        )

        if not rules:
            skipped_metrics.append(
                f"- Worksheet: {metric_worksheet}; "
                f"Variable: {metric_variable or 'Not specified'}"
            )
            continue

        normalized_rules = rules.upper()

        if normalized_rules.startswith("PROCESSING: SUBTOTAL"):
            processing_type = "SUBTOTAL - DO NOT EXTRACT OR CALCULATE"
        elif normalized_rules.startswith(
            "PROCESSING: DIRECT EXTRACTION"
        ):
            processing_type = "DIRECT EXTRACTION"
        else:
            processing_type = "DIRECT EXTRACTION (DEFAULT)"

        metric_blocks.append(
            f"""
TEMPLATE METRIC {len(metric_blocks) + 1}

Worksheet: {metric_worksheet}

Variable: {metric_variable}

Description: {metric.get("description") or "Not provided"}

Additional Rules: {rules}

Processing Type: {processing_type}
"""
        )

    metric_block = "\n".join(metric_blocks)

    skipped_block = (
        "\nSKIPPED METRICS\n"
        "The following metrics have no Additional Rules and are "
        "excluded from this recovery request. Do not extract them, "
        "calculate them, search for their values, or return N/A "
        "answer objects for them:\n"
        + "\n".join(skipped_metrics)
        + "\n"
        if skipped_metrics else ""
    )

    if not metric_blocks:
        return (
            f"{year_block}\n"
            "RECOVERY TASK\n"
            "No eligible metrics were supplied because none have "
            "Additional Rules. Do not perform extraction and do not "
            "return metric answer objects.\n"
            f"{skipped_block}"
        )

    extracted_block = (
        f"\nALREADY EXTRACTED METRICS\n{already_extracted}\n"
        "Avoid reusing these amounts unless explicitly permitted "
        "by the applicable Additional Rules.\n"
        if already_extracted else ""
    )

    previous_block = (
        f"\nPREVIOUS EXTRACTION TO VERIFY\n{previous_answer}\n"
        "Retain a previous value only when it is directly supported "
        "by the retrieved evidence and satisfies the template rules.\n"
        if previous_answer else ""
    )

    return (
        f"{year_block}\n"
        "TEMPLATE METRIC SPECIFICATION\n"
        f"{metric_block}"
        f"{skipped_block}"
        f"{extracted_block}"
        f"{previous_block}\n"
        "RECOVERY TASK\n"
        "Re-examine the annual report evidence for the eligible "
        "template metrics. Search relevant financial statements, "
        "notes, schedules, disclosures, synonyms, and comparative-"
        "year columns.\n\n"
        "EXTRACTION REQUIREMENTS\n"
        "1. Process only metrics with nonblank Additional Rules.\n"
        "2. Skip metrics without Additional Rules completely.\n"
        "3. Follow the complete Variable, Description, and "
        "Additional Rules for each eligible metric.\n"
        "4. Respect the Processing Type specified for each metric.\n"
        "5. Use the correct reporting entity and consolidation scope.\n"
        "6. Match each requested fiscal year exactly.\n"
        "7. Preserve the reported currency, units, scale, and precision.\n"
        "8. Apply the appropriate sign convention.\n"
        "9. Prevent duplicate allocation and double-counting.\n"
        "10. Aggregate values only when explicitly permitted "
        "and supported by source evidence.\n"
        "11. Reject candidates that do not match the metric definition.\n"
        "12. Return N/A only for eligible metrics with missing, "
        "ambiguous, or insufficient evidence.\n"
        "13. Provide exact source lines, printed values, supporting "
        "text, and actual PDF page numbers.\n"
        "14. Resolve competing values using their meaning, period, "
        "scope, units, and source evidence.\n"
        "15. Never fabricate or estimate unsupported figures.\n"
        "16. Never directly extract or calculate a metric marked "
        "PROCESSING: SUBTOTAL.\n"
        "17. Return one answer object per eligible metric and "
        "requested fiscal year.\n\n"
        "The evidence below may contain separate sections for "
        "different metrics. Match each section to its corresponding "
        "worksheet and Variable. Do not transfer evidence between "
        "metrics.\n\n"
        f"RETRIEVED ANNUAL REPORT CONTEXT\n{context}"
    )

```

### RAG_RECOVERY_NODE
```python

from functools import lru_cache
from typing import Any, Dict, List, Optional
from uuid import uuid4
import logging
import math
import os
import re
import unicodedata

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)


logger = logging.getLogger(__name__)

TEST_WORKSHEET = "Income_Statement"

CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)

COMPANY_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)

PRIMARY_STATEMENT_RE = re.compile(
    r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)"
    r"|balance\s+sheets?)\b",
    re.IGNORECASE,
)


def _normalize(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _parse_year(value: Any) -> Optional[int]:
    if value is None:
        return None

    year = _safe_int(value, -1)

    if 1900 <= year <= 2100:
        return year

    match = re.search(r"\b(?:19|20)\d{2}\b", str(value))

    return int(match.group()) if match else None


def _metric_key(metric: Dict[str, Any]) -> tuple:
    return (
        _normalize(metric.get("variable")),
        _normalize(metric.get("worksheet")),
    )


def _get_additional_rules(metric: Dict[str, Any]) -> str:
    for key, value in metric.items():
        normalized_key = re.sub(
            r"[^a-z0-9]",
            "",
            str(key).casefold(),
        )

        if normalized_key in {"additionalrules", "additionalrule"}:
            if value is not None and str(value).strip():
                return str(value).strip()

    return ""


def _normalize_metric(metric: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(metric)
    normalized["additional_rules"] = _get_additional_rules(metric)
    return normalized


def _get_page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]

    return bool(
        COMPANY_RE.search(head)
        and not CONSOLIDATED_RE.search(head)
    )


def _is_primary_statement(text: str) -> bool:
    first_line = next(
        (line.strip() for line in text.splitlines() if line.strip()),
        "",
    )

    return bool(PRIMARY_STATEMENT_RE.match(first_line))


def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = _get_additional_rules(metric).upper()

    if not rules:
        return "SKIP"

    if rules.startswith("PROCESSING: SUBTOTAL"):
        return "CALCULATE"

    return "EXTRACT"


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


def _filter_test_worksheet(
    metrics: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not TEST_WORKSHEET:
        return metrics

    return [
        metric
        for metric in metrics
        if _normalize(metric.get("worksheet"))
        == _normalize(TEST_WORKSHEET)
    ]


def _build_inmemory_index(
    pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []

    for page in pages:
        text = _get_page_text(page)

        if not text.strip() or _is_company_statement(text):
            continue

        page_number = _safe_int(
            page.get("page_number", page.get("page")),
            -1,
        )

        if page_number < 1:
            logger.warning(
                "Skipping selected page with invalid page number: %s",
                page_number,
            )
            continue

        categories = page.get("categories") or []

        if isinstance(categories, str):
            categories = [categories]

        metadata = {
            "page_number": page_number,
            "is_primary": _is_primary_statement(text),
            "categories": ",".join(
                str(category) for category in categories
            ),
        }

        if len(text) <= page_char_limit:
            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata,
                )
            )
        else:
            documents.extend(
                splitter.create_documents(
                    [text],
                    metadatas=[metadata],
                )
            )

    if not documents:
        logger.warning(
            "No valid documents were available to build the RAG index."
        )
        return None

    logger.info(
        "Building RAG index with %d document chunks.",
        len(documents),
    )

    return Chroma.from_documents(
        documents,
        embedding_model,
        ids=[
            f"doc_{index:06d}"
            for index in range(len(documents))
        ],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_query(metric: Dict[str, Any]) -> str:
    fields = [
        metric.get("variable"),
        metric.get("worksheet"),
        metric.get("description"),
        _get_additional_rules(metric),
    ]

    return " ".join(
        str(value).strip().replace("_", " ")
        for value in fields
        if value is not None and str(value).strip()
    )


@lru_cache(maxsize=2)
def _reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _rerank(
    docs: List[Document],
    query: str,
    settings: Any,
    top_n: int,
) -> List[Document]:
    if not docs:
        return []

    if not getattr(settings, "rag_rerank_enabled", True):
        return docs[:top_n]

    try:
        model = _reranker(settings.rag_rerank_model)

        scores = model.predict(
            [(query, doc.page_content) for doc in docs]
        )

        ranked = sorted(
            zip(scores, docs),
            key=lambda item: (
                -float(item[0]),
                not bool(item[1].metadata.get("is_primary", False)),
                _safe_int(
                    item[1].metadata.get("page_number"),
                    -1,
                ),
            ),
        )

        return [
            doc
            for _, doc in ranked[:top_n]
        ]

    except Exception:
        logger.exception(
            "Reranking failed. Using the original retrieval order."
        )
        return docs[:top_n]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        entries = []

        for item in items:
            if (
                _normalize(item.get("worksheet"))
                != _normalize(worksheet)
            ):
                continue

            answer = item.get("answer")

            if answer in (None, "", "N/A"):
                continue

            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0

            if (
                confidence >= 0.85
                and item.get("rag_extracted") == "Yes"
            ):
                entries.append(
                    f"{item.get('variable', '')}={answer}"
                )

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(
                f"{label}: " + "; ".join(entries)
            )

    return "\n".join(lines)


def _format_source_fields(fields: Any) -> List[str]:
    if isinstance(fields, str):
        fields = [fields]

    return [
        str(field).strip()
        for field in (fields or [])
        if field is not None and str(field).strip()
    ]


def _safe_hyperlink(
    page_number: Any,
    source_link: str,
) -> str:
    return build_hyperlink(
        _safe_int(page_number, -1),
        source_link,
    )


def _ensure_year_bucket(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    year: int,
) -> None:
    if year in answers_by_year:
        return

    base_answers = answers_by_year.get(None)

    if base_answers is None:
        logger.warning(
            "Cannot create year bucket %s: no baseline answer bucket.",
            year,
        )
        return

    answers_by_year[year] = [
        {
            **item,
            "answer": "N/A",
            "confidence": 0.0,
            "page_number": -1,
            "source_fields": [],
            "source_heading": None,
            "source_text": None,
            "source_link": "N/A",
            "rag_extracted": "No",
            "retrieved_chunks": [],
        }
        for item in base_answers
    ]

    logger.info(
        "Created a dynamic answer bucket for fiscal year %s.",
        year,
    )


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    response_years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
) -> bool:
    variable = metric.get("variable")
    worksheet = metric.get("worksheet")

    match_year = _parse_year(getattr(match, "year", None))

    valid_response_years = sorted({
        year
        for year in (
            _parse_year(value)
            for value in response_years
        )
        if year is not None
    })

    if match_year is None:
        if len(years) == 1 and years[0] is not None:
            year = years[0]
        elif years == [None] and len(valid_response_years) == 1:
            year = valid_response_years[0]
        elif years == [None] and not valid_response_years:
            year = None
        else:
            logger.warning(
                "Skipping %s: response does not identify a unique "
                "fiscal year. Target years: %s; response years: %s.",
                variable,
                years,
                valid_response_years,
            )
            return False
    else:
        year = match_year

    known_target_years = [
        target_year
        for target_year in years
        if target_year is not None
    ]

    if known_target_years and year not in known_target_years:
        logger.warning(
            "Skipping %s: returned year %s is not a target year %s.",
            variable,
            year,
            known_target_years,
        )
        return False

    if year not in answers_by_year:
        if years == [None] and year is not None:
            _ensure_year_bucket(answers_by_year, year)
        else:
            logger.warning(
                "Skipping %s: no answer bucket exists for year %s.",
                variable,
                year,
            )
            return False

    if year not in answers_by_year:
        return False

    match_variable = _normalize(
        getattr(match, "variable", "")
    )
    match_worksheet = _normalize(
        getattr(match, "worksheet", "")
    )

    if (
        match_variable != _normalize(variable)
        or match_worksheet != _normalize(worksheet)
    ):
        logger.warning(
            "Skipping mismatched response metric: worksheet=%r, "
            "variable=%r.",
            getattr(match, "worksheet", ""),
            getattr(match, "variable", ""),
        )
        return False

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"", "N/A", "NA", "NONE"}:
        logger.info(
            "No extractable value returned for %s (%s).",
            variable,
            year,
        )
        return False

    source_fields = _format_source_fields(
        getattr(match, "source_fields", None)
    )

    source_text = str(
        getattr(match, "source_text", None) or ""
    ).strip()

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    if not source_fields or not source_text or page_number < 1:
        logger.warning(
            "Rejecting %s (%s): incomplete source evidence. "
            "Source fields: %s; source text present: %s; page: %s.",
            variable,
            year,
            bool(source_fields),
            bool(source_text),
            page_number,
        )
        return False

    retrieved_page_numbers = {
        _safe_int(doc.metadata.get("page_number"), -1)
        for doc in retrieved_docs
    }

    if page_number not in retrieved_page_numbers:
        logger.warning(
            "Rejecting %s (%s): reported source page %s was not "
            "included in the retrieved context. Retrieved pages: %s.",
            variable,
            year,
            page_number,
            sorted(retrieved_page_numbers),
        )
        return False

    try:
        confidence = float(
            getattr(match, "confidence", 0) or 0
        )

        if not math.isfinite(confidence):
            confidence = 0.0

        confidence = max(0.0, min(confidence, 1.0))

    except (TypeError, ValueError):
        confidence = 0.0

    retrieved_chunks = [
        {
            "page_number": _safe_int(
                doc.metadata.get("page_number"),
                -1,
            ),
            "content": doc.page_content,
        }
        for doc in retrieved_docs
    ]

    for item in answers_by_year[year]:
        if (
            _metric_key(item) == _metric_key(metric)
            and item.get("answer") == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": confidence,
                "source_fields": source_fields,
                "source_heading": getattr(
                    match,
                    "source_heading",
                    None,
                ),
                "source_text": source_text,
                "page_number": page_number,
                "formula": metric.get("formula"),
                "source_link": _safe_hyperlink(
                    page_number,
                    source_link,
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": retrieved_chunks,
            })

            logger.info(
                "Accepted extraction: worksheet=%s, metric=%s, "
                "year=%s, answer=%s, page=%s, confidence=%.3f.",
                worksheet,
                variable,
                year,
                answer,
                page_number,
                confidence,
            )
            return True

    logger.warning(
        "No matching N/A output row found for %s (%s).",
        variable,
        year,
    )

    return False


def _create_metric_context(
    metric: Dict[str, Any],
    retriever: Any,
    settings: Any,
    rerank_top_n: int,
) -> tuple:
    query = _build_query(metric)
    docs = retriever.invoke(query)

    logger.info(
        "Retrieved %d chunks for metric %s.",
        len(docs),
        metric.get("variable"),
    )

    docs = _rerank(
        docs=docs,
        query=query,
        settings=settings,
        top_n=rerank_top_n,
    )

    unique_docs = []
    seen = set()

    for doc in docs:
        if _is_company_statement(doc.page_content):
            continue

        key = (
            doc.metadata.get("page_number"),
            doc.page_content,
        )

        if key in seen:
            continue

        seen.add(key)
        unique_docs.append(doc)

    context = "\n\n".join(
        f"[Page {doc.metadata.get('page_number', '?')}]\n"
        f"{doc.page_content}"
        for doc in unique_docs
    )

    logger.info(
        "Metric %s has %d context chunks after reranking.",
        metric.get("variable"),
        len(unique_docs),
    )

    return context, unique_docs


def _extract_metric_batches(
    *,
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
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )

    batch_size = max(
        _safe_int(
            getattr(settings, "rag_batch_size", 4),
            4,
        ),
        1,
    )

    for batch_start in range(0, len(metrics), batch_size):
        batch_number = batch_start // batch_size + 1
        batch = metrics[batch_start:batch_start + batch_size]

        batch_contexts = []
        metric_context_docs = {}
        batch_metrics = []

        for metric in batch:
            variable = metric.get("variable", "")

            try:
                context, context_docs = _create_metric_context(
                    metric=metric,
                    retriever=retriever,
                    settings=settings,
                    rerank_top_n=rerank_top_n,
                )

                if not context.strip():
                    errors.append(
                        f"No relevant context found for '{variable}'."
                    )
                    logger.warning(
                        "No context retrieved for metric %s.",
                        variable,
                    )
                    continue

                key = _metric_key(metric)
                metric_context_docs[key] = context_docs
                batch_metrics.append(metric)

                batch_contexts.append(
                    f"""
EVIDENCE FOR METRIC: {variable}
WORKSHEET: {metric.get("worksheet", "")}

{context}
"""
                )

            except Exception as exc:
                errors.append(
                    f"Retrieval failed for '{variable}': {exc}"
                )
                logger.exception(
                    "Retrieval failed for metric %s.",
                    variable,
                )

        if not batch_metrics:
            logger.warning(
                "Batch %s has no metrics with retrieved context.",
                batch_number,
            )
            continue

        combined_context = "\n\n".join(batch_contexts)

        worksheets = {
            metric.get("worksheet", "")
            for metric in batch_metrics
        }

        already_extracted = "\n".join(
            _format_already_extracted(
                answers_by_year,
                worksheet,
            )
            for worksheet in worksheets
        )

        prompt = build_rag_recovery_user_prompt(
            variable="",
            years=years,
            context=combined_context,
            already_extracted=already_extracted,
            metrics=batch_metrics,
        )

        try:
            logger.info(
                "Invoking RAG batch %s with %d metrics.",
                batch_number,
                len(batch_metrics),
            )

            response: MultiYearExtractionResponse = (
                structured_llm.invoke([
                    SystemMessage(
                        content=RAG_RECOVERY_SYSTEM_PROMPT
                    ),
                    HumanMessage(content=prompt),
                ])
            )

            response_answers = response.answers or []
            response_errors = response.errors or []
            response_years = response.years or []

            errors.extend(response_errors)

            logger.info(
                "RAG batch %s response: %d answers, %d errors, "
                "reported years=%s.",
                batch_number,
                len(response_answers),
                len(response_errors),
                response_years,
            )

            accepted_count = 0

            for match in response_answers:
                match_key = (
                    _normalize(
                        getattr(match, "variable", "")
                    ),
                    _normalize(
                        getattr(match, "worksheet", "")
                    ),
                )

                metric = next(
                    (
                        item
                        for item in batch_metrics
                        if _metric_key(item) == match_key
                    ),
                    None,
                )

                if metric is None:
                    logger.warning(
                        "Ignoring unexpected metric in batch response: "
                        "worksheet=%s, variable=%s.",
                        getattr(match, "worksheet", ""),
                        getattr(match, "variable", ""),
                    )
                    continue

                accepted = _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    response_years=response_years,
                    retrieved_docs=metric_context_docs.get(
                        match_key,
                        [],
                    ),
                    source_link=source_link,
                )

                if accepted:
                    accepted_count += 1

            logger.info(
                "RAG batch %s completed: %d accepted extractions "
                "from %d returned answers.",
                batch_number,
                accepted_count,
                len(response_answers),
            )

        except Exception as exc:
            batch_variables = [
                metric.get("variable", "")
                for metric in batch_metrics
            ]

            errors.append(
                f"RAG recovery failed for batch {batch_number} "
                f"({', '.join(batch_variables)}): {exc}"
            )

            logger.exception(
                "RAG recovery failed for batch %s.",
                batch_number,
            )


def _get_latest_year(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> Optional[int]:
    available_years = [
        year
        for year in answers_by_year
        if isinstance(year, int)
    ]

    return max(available_years) if available_years else None


def _build_source_link(
    settings: Any,
    state: FinancialGraphState,
) -> str:
    base_link = str(
        getattr(settings, "sharepoint_link", "") or ""
    )
    pdf_file_name = str(
        state.get("pdf_file_name") or ""
    ).replace(" ", "%20")

    if not base_link:
        return ""

    if pdf_file_name and not base_link.endswith("/"):
        base_link += "/"

    return base_link + pdf_file_name


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = [
        _normalize_metric(metric)
        for metric in (state.get("excel_data", []) or [])
    ]

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number", page.get("page")),
            -1,
        ),
    )

    errors = list(state.get("errors", []) or [])

    logger.info(
        "RAG input received: %d template metrics and %d selected pages.",
        len(excel_data),
        len(selected_pages),
    )

    for metric in excel_data:
        logger.info(
            "Template metric: worksheet=%r, variable=%r, "
            "additional_rules_present=%s, processing_type=%s.",
            metric.get("worksheet"),
            metric.get("variable"),
            bool(_get_additional_rules(metric)),
            _get_processing_type(metric),
        )

    if not selected_pages:
        logger.warning("No selected pages available for RAG.")

        empty = [
            _empty_answer(metric)
            for metric in excel_data
        ]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {None: empty},
            "years": [],
            "errors": errors + [
                "No selected pages available for RAG."
            ],
            "use_rag": False,
        }

    detected_years = detect_years(selected_pages) or []

    years = sorted(
        {
            year
            for year in (
                _parse_year(value)
                for value in detected_years
            )
            if year is not None
        },
        reverse=True,
    )

    if not years:
        years = [None]

    logger.info(
        "Fiscal years detected for RAG: %s.",
        years,
    )

    answers_by_year = {
        year: [
            _empty_answer(metric)
            for metric in excel_data
        ]
        for year in years
    }

    metrics = sorted(
        excel_data,
        key=lambda metric: (
            str(metric.get("worksheet", "")),
            _safe_int(metric.get("row_id")),
        ),
    )

    metrics = _filter_test_worksheet(metrics)

    logger.info(
        "Metrics remaining after TEST_WORKSHEET filter (%s): %d.",
        TEST_WORKSHEET,
        len(metrics),
    )

    if not metrics:
        logger.warning(
            "No metrics matched the test worksheet filter: %s.",
            TEST_WORKSHEET,
        )

        latest = _get_latest_year(answers_by_year)
        answers = answers_by_year.get(latest, [])

        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [
                year for year in answers_by_year
                if year is not None
            ],
            "errors": errors,
            "use_rag": False,
        }

    direct_metrics = [
        metric
        for metric in metrics
        if _get_processing_type(metric) == "EXTRACT"
    ]

    subtotal_metrics = [
        metric
        for metric in metrics
        if _get_processing_type(metric) == "CALCULATE"
    ]

    skipped_metrics = [
        metric
        for metric in metrics
        if _get_processing_type(metric) == "SKIP"
    ]

    logger.info(
        "Metric eligibility: %d direct extraction, %d subtotal, "
        "%d skipped due to blank Additional Rules.",
        len(direct_metrics),
        len(subtotal_metrics),
        len(skipped_metrics),
    )

    if subtotal_metrics:
        logger.info(
            "Subtotal metrics excluded from RAG extraction: %s.",
            [
                metric.get("variable")
                for metric in subtotal_metrics
            ],
        )

    if skipped_metrics:
        logger.warning(
            "Metrics skipped because Additional Rules are blank: %s.",
            [
                metric.get("variable")
                for metric in skipped_metrics
            ],
        )

    if not direct_metrics:
        logger.warning(
            "No eligible direct extraction metrics are available."
        )

        latest = _get_latest_year(answers_by_year)
        answers = answers_by_year.get(latest, [])

        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [
                year for year in answers_by_year
                if year is not None
            ],
            "errors": errors,
            "use_rag": False,
        }

    settings = get_settings()
    source_link = _build_source_link(settings, state)

    try:
        azure_endpoint = os.environ.get(
            "AZURE_OPENAI_ENDPOINT"
        )

        if not azure_endpoint:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT environment variable is missing."
            )

        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=azure_endpoint,
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                settings.azure_openai_api_version,
            ),
        )

        vectorstore = _build_inmemory_index(
            pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=_safe_int(
                settings.rag_chunk_size,
                2000,
            ),
            chunk_overlap=_safe_int(
                settings.rag_chunk_overlap,
                200,
            ),
            page_char_limit=_safe_int(
                getattr(settings, "rag_page_char_limit", 4000),
                4000,
            ),
        )

        if vectorstore is None:
            raise ValueError(
                "Unable to build the RAG index. "
                "No valid selected page content was indexed."
            )

        llm = state.get("llm")

        if llm is None:
            logger.warning(
                "No LLM found in graph state. Creating a fallback LLM."
            )
            llm = create_llm(
                azure_deployment=settings.rag_llm_model,
                top_p=1.0,
            )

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
        logger.exception("RAG initialization failed.")

        empty = [
            _empty_answer(metric)
            for metric in excel_data
        ]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": answers_by_year,
            "years": [
                year for year in answers_by_year
                if year is not None
            ],
            "errors": errors + [
                f"RAG initialization failed: {exc}"
            ],
            "use_rag": False,
        }

    retrieve_k = max(
        _safe_int(
            settings.rag_similarity_top_k,
            10,
        )
        * max(
            _safe_int(
                getattr(settings, "rag_retrieve_multiplier", 1),
                1,
            ),
            1,
        ),
        20,
    )

    rerank_top_n = max(
        _safe_int(
            settings.rag_rerank_top_n,
            8,
        ),
        1,
    )

    logger.info(
        "Starting RAG extraction: metrics=%d, retrieve_k=%d, "
        "rerank_top_n=%d, batch_size=%d.",
        len(direct_metrics),
        retrieve_k,
        rerank_top_n,
        max(
            _safe_int(
                getattr(settings, "rag_batch_size", 4),
                4,
            ),
            1,
        ),
    )

    _extract_metric_batches(
        metrics=direct_metrics,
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

    extracted_count = sum(
        1
        for items in answers_by_year.values()
        for item in items
        if item.get("rag_extracted") == "Yes"
    )

    latest = _get_latest_year(answers_by_year)
    answers = answers_by_year.get(
        latest,
        answers_by_year.get(None, []),
    )

    output_years = sorted(
        [
            year
            for year in answers_by_year
            if year is not None
        ],
        reverse=True,
    )

    logger.info(
        "RAG recovery completed: %d values extracted across "
        "%d fiscal year buckets.",
        extracted_count,
        len(answers_by_year),
    )

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": output_years,
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }

```
