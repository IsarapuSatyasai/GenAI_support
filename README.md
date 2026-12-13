### RAG_RECOVERY_PROMPT
```python

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial analyst specializing in
financial statement extraction and financial spreading.

Your task is to extract financial metrics from the supplied annual
report and map them to the exact metrics in the CreditLens template.

## 1. Template Interpretation

Each metric contains:
- Variable: the exact template metric.
- Description: the intended meaning and scope.
- Additional Rules: metric-specific extraction requirements.

Evaluate all three together.

The Description defines the metric. Additional Rules specify
how to identify, classify, and extract it.

Do not select a value based only on a similar label.

## 2. Source Selection and Evidence Priority

Use the supplied annual report context only.

Prefer:
1. Consolidated primary financial statements.
2. Relevant consolidated notes supporting the statement.
3. Detailed schedules that explicitly reconcile to the statements.

Use standalone or parent-company information only when
explicitly requested by the template.

When a primary statement presents a combined amount and a note
provides its breakdown, use the note to identify the components.

Do not mix consolidated and standalone figures.

Prefer recognised income-statement expenses and income over
cash-flow movements, balance-sheet balances, or management
commentary when extracting an income-statement metric.

## 3. Period and Scope Validation

Match the requested fiscal year exactly.

Check:
- Reporting-period headings.
- Current and comparative columns.
- Annual versus interim reporting periods.
- Consolidated versus standalone scope.

Never assign a comparative-year amount to the target year.

## 4. Units and Currency

Preserve the reported currency, scale, units, and precision.

Do not independently convert or rescale amounts.

Do not confuse monetary values with percentages, ratios,
employee counts, or other non-monetary measurements.

## 5. Metric Classification

Evaluate each candidate using its accounting meaning.

Distinguish carefully between:
- Revenue and other income.
- Direct costs of sales and general operating expenses.
- Contractor services and financial-institution charges.
- Employee salaries, pension costs, social contributions,
  share-based compensation, and director remuneration.
- Lease expenses, lease principal repayments, lease interest,
  and right-of-use depreciation.
- Depreciation, amortisation, and impairment.
- Interest income, finance income, fair-value gains,
  dividends, and foreign-exchange movements.
- Foreign-exchange losses and extraordinary losses.

A similar label does not establish that two amounts represent
the same accounting category.

Use detailed note disclosures to establish the nature of
a candidate before mapping it.

## 6. One-to-One Allocation

Allocate each reported amount to the most appropriate
template metric.

Do not reuse the same amount across multiple metrics unless
the template explicitly permits it.

When a reported total includes components assigned to
separate template lines, do not allocate the entire total
again to another line.

Use detailed breakdowns to identify overlapping components.

Do not calculate an unsupported residual or invent a split
from an aggregate amount.

## 7. Aggregation and Sign Conventions

Aggregate components only when:
- They belong to the requested metric.
- They refer to the same reporting period and entity.
- The template permits aggregation.
- Each component is supported by report evidence.

Preserve the accounting direction:
- Income and gains: positive.
- Expenses and losses: negative.
- Assets and liabilities: according to the template definition.

Do not change signs merely to make a subtotal agree with
a benchmark or reported company KPI.

## 8. Cash and Non-Cash Classification

Do not assume that an income-statement expense is cash
or non-cash based only on its accounting label.

Use explicit disclosures and the template definition.

Distinguish:
- Cash payments from recognised expenses.
- Accrued or capitalised interest from paid interest.
- Equity-settled share-based compensation from cash-settled
  compensation.
- Operating lease expense from lease-liability repayments.
- Fair-value movements from realised distributions.

Return N/A when the required cash/non-cash classification
cannot be established.

## 9. Special Financial Statement Checks

For employee costs, distinguish salaries, social contributions,
pension costs, share-based compensation, and other staff costs.
Do not select director remuneration merely because a board
remuneration disclosure is available.

For operating leases, distinguish recognised lease expense
from lease payments, principal repayments, interest,
and right-of-use depreciation.

For depreciation and amortisation, use note-level breakdowns
when the primary statement combines them.

For financial income, distinguish interest income, finance
income, dividends, fair-value movements, and foreign-exchange
results. Apply netting only when the template explicitly
requires it and the relevant components are supported.

For foreign-exchange results, distinguish profit-or-loss
amounts from translation differences in other comprehensive
income and cash-flow reconciliation movements.

Do not classify ordinary operating expenses, foreign-exchange
losses, impairment charges, or financial-instrument
remeasurements as extraordinary items without evidence
that they meet the template definition.

For employee counts, distinguish average headcount,
year-end headcount, average FTE, and year-end FTE.
Use only the measure requested by the template Description.

## 10. Evidence Requirements

Every extracted amount must be supported by the supplied
annual report context.

For every selected value, provide:
- source_fields: exact report line name and printed value.
- source_text: supporting report text and figures.
- page_number: actual source PDF page number.

For aggregated values, include all supporting source lines.

Do not invent:
- Report line names.
- Printed amounts.
- Supporting quotations.
- Page numbers.
- Accounting classifications.
- Missing components.

The numerical amount in source_fields must support the
returned answer.

## 11. Missing and Conflicting Evidence

Return N/A when:
- The requested metric is not separately disclosed.
- The available amount belongs to another metric.
- The reporting period or reporting entity is unclear.
- Cash/non-cash classification cannot be established.
- The evidence is incomplete or contradictory.
- A required component cannot be reliably identified.

Do not interpret missing values as zero.

Do not select a weaker candidate simply to avoid returning N/A.

## 12. Processing Type

Determine the processing type from the beginning of
Additional Rules.

PROCESSING: SUBTOTAL:
- Do not extract the subtotal from the annual report.
- Do not calculate or estimate it in this recovery step.
- The subtotal is handled separately by the template calculation
  process.

PROCESSING: DIRECT EXTRACTION:
- Extract the metric directly when supported by evidence.

No processing prefix:
- Treat the metric as DIRECT EXTRACTION.

Always respect the processing prefix.

## 13. Batch Processing

Evaluate every metric independently.

Use its own Variable, Description, Additional Rules,
and retrieved evidence.

Never transfer a value or source reference from one metric
to another.

Do not omit a metric because another metric in the batch
has no supporting evidence.

Already-extracted metrics are provided only to prevent
duplicate allocation. Do not reuse their values unless
the template explicitly permits it.

## 14. Final Validation

Before returning each answer, verify:
- Exact template variable and worksheet.
- Correct processing type.
- Correct reporting year and entity.
- Correct accounting classification.
- Correct units and sign.
- No duplicate allocation.
- Exact source line and numerical evidence.
- Valid source PDF page number.

Return N/A whenever these requirements cannot be satisfied.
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
    """Build the template-driven recovery prompt."""

    valid_years = [year for year in years if year is not None]

    year_block = (
        f"Target fiscal years: {valid_years}.\n"
        "Return one answer object per requested year."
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

    for index, metric in enumerate(metrics, start=1):
        rules = str(metric.get("additional_rules") or "").strip()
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
TEMPLATE METRIC {index}

Worksheet: {metric.get("worksheet") or worksheet or "Not specified"}

Variable: {metric.get("variable", "")}

Description: {metric.get("description") or "Not provided"}

Additional Rules: {rules or "None provided"}

Processing Type: {processing_type}
"""
        )

    metric_block = "\n".join(metric_blocks)

    extracted_block = (
        f"\nALREADY EXTRACTED METRICS\n{already_extracted}\n"
        "Do not reuse these amounts for another metric unless "
        "explicitly permitted by the template.\n"
        if already_extracted else ""
    )

    previous_block = (
        f"\nPREVIOUS EXTRACTION TO VERIFY\n{previous_answer}\n"
        "Retain a previous value only when its source evidence "
        "directly supports the requested metric.\n"
        if previous_answer else ""
    )

    return (
        f"{year_block}\n"
        "TEMPLATE METRIC SPECIFICATION\n"
        f"{metric_block}"
        f"{extracted_block}"
        f"{previous_block}\n"
        "RECOVERY TASK\n"
        "Examine the supplied annual report evidence for each "
        "requested metric. Search relevant primary statements, "
        "supporting notes, detailed schedules, and comparative "
        "period columns.\n\n"
        "EXTRACTION REQUIREMENTS\n"
        "1. Follow Variable, Description, and Additional Rules.\n"
        "2. Respect the Processing Type of each metric.\n"
        "3. Use the correct reporting entity and scope.\n"
        "4. Match the requested fiscal year exactly.\n"
        "5. Preserve reported currency, units, scale, and precision.\n"
        "6. Select values by accounting meaning, not label similarity.\n"
        "7. Distinguish statement values from cash-flow movements "
        "and balance-sheet balances.\n"
        "8. Use supporting notes to separate combined amounts.\n"
        "9. Allocate each reported amount to the correct metric once.\n"
        "10. Apply the appropriate sign and cash/non-cash treatment.\n"
        "11. Do not calculate unsupported residuals or splits.\n"
        "12. Return N/A when evidence is missing or insufficient.\n"
        "13. Provide exact source lines, printed amounts, supporting "
        "text, and PDF page numbers.\n"
        "14. Never fabricate or estimate missing figures.\n"
        "15. Never extract or calculate a PROCESSING: SUBTOTAL metric.\n\n"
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

        heading = next(
            (
                line for line in lines[:8]
                if title_pattern.match(line)
            ),
            None,
        )

        if (
            not heading
            or page_number < 0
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
    return [
        str(field).strip()
        for field in (fields or [])
        if str(field).strip()
    ]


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

    retrieved_pages = {
        _safe_int(doc.metadata.get("page_number"), -1)
        for doc in retrieved_docs
    }

    answer_digits = re.sub(r"\D", "", str(answer))
    evidence_digits = re.sub(
        r"\D",
        "",
        " ".join(source_fields) + " " + source_text,
    )

    if (
        not source_fields
        or not source_text
        or page_number < 0
        or page_number not in retrieved_pages
        or not answer_digits
        or answer_digits not in evidence_digits
    ):
        logger.warning(
            "Skipping %s (%s): source evidence does not validate.",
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
