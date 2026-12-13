### RAG_RECOVERY_PROMPT
```python

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial analyst specializing in extracting financial and business information from annual reports and mapping it into predefined financial spreading templates.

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

2. Additional Rules Eligibility:
   Additional Rules determine whether a metric is eligible for
   extraction.

   - If Additional Rules are blank, missing, or contain only
     whitespace, SKIP the metric completely.
   - Do not search for, extract, calculate, estimate, or infer
     a value for a metric without Additional Rules.
   - Do not return an answer object or N/A for a skipped metric.
   - Do not interpret a blank Additional Rules field as permission
     to perform unrestricted extraction.
   - Apply this condition consistently across every worksheet,
     metric, reporting entity, and annual report.
   - If Additional Rules are present, evaluate the Variable,
     Description, and Additional Rules together before extraction.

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
    """Build a template-driven recovery prompt for eligible metrics."""

    valid_years = [year for year in years if year is not None]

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


def _filter_test_worksheet(metrics):
    if not TEST_WORKSHEET:
        return metrics

    return [
        metric for metric in metrics
        if _normalize(metric.get("worksheet", ""))
        == _normalize(TEST_WORKSHEET)
    ]


def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = str(metric.get("additional_rules") or "").strip().upper()

    if rules.startswith("PROCESSING: SUBTOTAL"):
        return "CALCULATE"

    if rules.startswith("PROCESSING: DIRECT EXTRACTION"):
        return "EXTRACT"

    return "EXTRACT"


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
        return default if not math.isfinite(number) else int(number)
    except (TypeError, ValueError):
        return default


def _normalize(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        COMPANY_RE.search(head)
        and not CONSOLIDATED_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    return [
        page
        for page in pages
        if not _is_company_statement(
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )
    ]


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


def _primary_statement_docs(
    pages: List[Dict[str, Any]],
) -> List[Document]:
    title_pattern = re.compile(
        r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
        r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
        r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)"
        r"|balance\s+sheets?)\b",
        re.IGNORECASE,
    )

    docs = []
    seen_pages = set()

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )

        if not text.strip() or _is_company_statement(text):
            continue

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        page_number = _safe_int(
            page.get("page_number", page.get("page")),
            -1,
        )

        if (
            not lines
            or not title_pattern.match(lines[0])
            or page_number in seen_pages
        ):
            continue

        seen_pages.add(page_number)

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

    docs = []

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )

        if not text.strip() or _is_company_statement(text):
            continue

        metadata = {
            "page_number": _safe_int(
                page.get("page_number", page.get("page")),
                -1,
            ),
            "is_company": False,
            "categories": ",".join(page.get("categories") or []),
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

    return Chroma.from_documents(
        docs,
        embedding_model,
        ids=[f"doc_{i:06d}" for i in range(len(docs))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_query(
    variable: str,
    worksheet: str,
    description: str,
    additional_rules: str,
) -> str:
    return " ".join(
        part.strip()
        for part in (
            variable,
            worksheet.replace("_", " "),
            description,
            additional_rules,
        )
        if part and part.strip()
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
    docs = [
        doc for doc in docs
        if not _is_company_statement(doc.page_content)
    ]

    if not docs:
        return []

    try:
        model = _reranker(settings.rag_rerank_model)

        scores = model.predict([
            (query, doc.page_content)
            for doc in docs
        ])

        ranked = sorted(
            zip(scores, docs),
            key=lambda item: (
                -float(item[0]),
                _safe_int(item[1].metadata.get("page_number")),
            ),
        )

        return [
            doc for _, doc in ranked[:top_n]
        ]

    except Exception:
        logger.exception(
            "Reranking failed; using retrieval order."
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
            if _normalize(item.get("worksheet")) != _normalize(worksheet):
                continue

            answer = item.get("answer")

            if answer in (None, "", "N/A"):
                continue

            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0

            if confidence >= 0.85 and item.get("rag_extracted") == "Yes":
                entries.append(
                    f"{item['variable']}={answer}"
                )

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(
                f"{label}: " + "; ".join(entries)
            )

    return "\n".join(lines)


def _format_source_fields(
    fields: Any,
    answer: str,
) -> List[str]:
    result = [
        str(field).strip()
        for field in (fields or [])
        if str(field).strip()
    ]

    clean_answer = str(answer or "").strip().strip("()-")

    if len(result) == 1 and clean_answer:
        if not re.search(r"\d", result[0]):
            result[0] = f"{result[0]} – {clean_answer}"

    return result


def _safe_hyperlink(
    page_number: Any,
    source_link: str,
) -> str:
    return build_hyperlink(
        _safe_int(page_number, -1),
        source_link,
    )


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    variable = metric.get("variable")
    worksheet = metric.get("worksheet")

    match_year = getattr(match, "year", None)

    if match_year is None:
        if len(years) != 1:
            logger.warning(
                "Skipping %s: response does not specify its fiscal year.",
                variable,
            )
            return
        year = years[0]
    else:
        year = _safe_int(match_year, -1)

    if year not in answers_by_year:
        return

    if (
        _normalize(getattr(match, "variable", ""))
        != _normalize(variable)
        or _normalize(getattr(match, "worksheet", ""))
        != _normalize(worksheet)
    ):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"", "N/A", "NA", "NONE"}:
        return

    source_fields = _format_source_fields(
        getattr(match, "source_fields", None),
        str(answer),
    )

    source_text = str(
        getattr(match, "source_text", None) or ""
    ).strip()

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    if not source_fields or not source_text or page_number < 0:
        logger.warning(
            "Skipping %s (%s): incomplete source evidence.",
            variable,
            year,
        )
        return

    try:
        confidence = float(
            getattr(match, "confidence", 0) or 0
        )
        if not math.isfinite(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0

    for item in answers_by_year[year]:
        if (
            _normalize(item.get("variable")) == _normalize(variable)
            and _normalize(item.get("worksheet")) == _normalize(worksheet)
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
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            doc.metadata.get("page_number"),
                            -1,
                        ),
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ],
            })
            break


def _create_metric_context(
    metric: Dict[str, Any],
    retriever: Any,
    primary_docs: List[Document],
    settings: Any,
    rerank_top_n: int,
) -> tuple[str, List[Document]]:
    variable = metric.get("variable", "")
    worksheet = metric.get("worksheet", "")
    description = metric.get("description", "")
    additional_rules = metric.get("additional_rules", "")

    query = _build_query(
        variable=variable,
        worksheet=worksheet,
        description=description,
        additional_rules=additional_rules,
    )

    docs = retriever.invoke(query)

    if getattr(settings, "rag_rerank_enabled", True):
        docs = _rerank(
            docs,
            query,
            settings,
            rerank_top_n,
        )
    else:
        docs = docs[:rerank_top_n]

    primary_pages = {
        doc.metadata.get("page_number")
        for doc in primary_docs
    }

    context_docs = list(primary_docs)
    seen = {
        (
            doc.metadata.get("page_number"),
            doc.page_content,
        )
        for doc in primary_docs
    }

    for doc in docs:
        if _is_company_statement(doc.page_content):
            continue

        page_number = doc.metadata.get("page_number")

        if page_number in primary_pages:
            continue

        key = (page_number, doc.page_content)

        if key in seen:
            continue

        context_docs.append(doc)
        seen.add(key)

    context = "\n\n".join(
        f"[Page {doc.metadata.get('page_number', '?')}]\n"
        f"{doc.page_content}"
        for doc in context_docs
    )

    return context, context_docs


def _extract_metric_batches(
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
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )
    batch_size = max(
        _safe_int(getattr(settings, "rag_batch_size", 4), 4),
        1,
    )

    batches = [
        metrics[index:index + batch_size]
        for index in range(0, len(metrics), batch_size)
    ]

    for batch_number, batch in enumerate(batches, start=1):
        batch_contexts = []
        metric_context_docs = {}

        try:
            for metric in batch:
                variable = metric.get("variable", "")

                context, context_docs = _create_metric_context(
                    metric=metric,
                    retriever=retriever,
                    primary_docs=primary_docs,
                    settings=settings,
                    rerank_top_n=rerank_top_n,
                )

                if not context.strip():
                    errors.append(
                        f"No relevant context found for '{variable}'."
                    )
                    continue

                metric_context_docs[
                    (
                        _normalize(metric.get("variable")),
                        _normalize(metric.get("worksheet")),
                    )
                ] = context_docs

                batch_contexts.append(
                    f"""
EVIDENCE FOR METRIC: {variable}
WORKSHEET: {metric.get("worksheet", "")}

{context}
"""
                )

            if not batch_contexts:
                continue

            batch_metrics = [
                metric for metric in batch
                if (
                    _normalize(metric.get("variable")),
                    _normalize(metric.get("worksheet")),
                ) in metric_context_docs
            ]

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

            logger.info(
                "Processing RAG batch %s with %s metrics.",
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

            errors.extend(response.errors or [])

            for match in response.answers or []:
                match_key = (
                    _normalize(getattr(match, "variable", "")),
                    _normalize(getattr(match, "worksheet", "")),
                )

                metric = next(
                    (
                        item for item in batch_metrics
                        if (
                            _normalize(item.get("variable")),
                            _normalize(item.get("worksheet")),
                        ) == match_key
                    ),
                    None,
                )

                if metric is None:
                    logger.warning(
                        "Ignoring unexpected metric in batch response: %s",
                        getattr(match, "variable", ""),
                    )
                    continue

                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    retrieved_docs=metric_context_docs.get(
                        match_key,
                        [],
                    ),
                    source_link=source_link,
                )

        except Exception as exc:
            batch_variables = [
                metric.get("variable", "")
                for metric in batch
            ]

            errors.append(
                f"RAG recovery failed for batch "
                f"{batch_number} ({', '.join(batch_variables)}): {exc}"
            )

            logger.exception(
                "RAG recovery failed for batch %s.",
                batch_number,
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number", page.get("page"))
        ),
    )

    selected_pages = _filter_consolidated_pages(
        selected_pages
    )

    errors = list(state.get("errors", []) or [])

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
                "No selected pages available for RAG."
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

    metrics = sorted(
        excel_data,
        key=lambda metric: (
            str(metric.get("worksheet", "")),
            _safe_int(metric.get("row_id")),
        ),
    )

    metrics = _filter_test_worksheet(metrics)

    if not metrics:
        latest = years[0]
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
            "use_rag": False,
        }

    direct_metrics = [
        metric for metric in metrics
        if _get_processing_type(metric) == "EXTRACT"
    ]

    subtotal_metrics = [
        metric for metric in metrics
        if _get_processing_type(metric) == "CALCULATE"
    ]

    if subtotal_metrics:
        logger.info(
            "Skipping direct extraction for %s subtotal metrics: %s",
            len(subtotal_metrics),
            [
                metric.get("variable")
                for metric in subtotal_metrics
            ],
        )

    if not direct_metrics:
        latest = years[0]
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
            "use_rag": False,
        }

    settings = get_settings()

    source_link = (
        settings.sharepoint_link
        + state.get("pdf_file_name", "").replace(" ", "%20")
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
                "Unable to build the RAG index."
            )

        llm = create_llm(
            azure_deployment=settings.rag_llm_model,
            top_p=1.0,
        )

        try:
            llm = llm.bind(
                temperature=0.0,
                seed=42,
            )
        except Exception:
            llm = llm.bind(
                temperature=0.0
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
        logger.exception(
            "RAG initialization failed"
        )

        return {
            "errors": errors + [
                f"RAG initialization failed: {exc}"
            ],
            "use_rag": False,
        }

    primary_docs = _primary_statement_docs(
        selected_pages
    )

    retrieve_k = max(
        _safe_int(
            settings.rag_similarity_top_k,
            10,
        )
        * max(
            _safe_int(
                getattr(
                    settings,
                    "rag_retrieve_multiplier",
                    1,
                ),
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

    _extract_metric_batches(
        metrics=direct_metrics,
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

    latest = years[0]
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
