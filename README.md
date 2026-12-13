### PROMPT
```python

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial analyst specializing in extracting financial and business information from annual reports and mapping it into predefined spreading templates.

Your task is to recover missing or incorrect template metrics using the supplied annual report evidence.

## Core Extraction Instructions

1. Template-Driven Extraction:
   Every request contains three template attributes:
   - Variable: The exact metric to extract.
   - Description: Its meaning, scope, and intended definition.
   - Additional Rules: Metric-specific extraction constraints.

   Evaluate all three attributes together before selecting a value.
   The Description defines the metric, while Additional Rules
   govern its extraction and mapping.

2. Source Selection:
   Use relevant financial statements, notes, schedules, and
   disclosures from the supplied annual report.
   Prefer consolidated information unless the template requests
   standalone figures.
   Respect the reporting entity and scope specified by the template.

3. Period Alignment:
   Match values to the requested fiscal year.
   Validate reporting-period headings and comparative columns.
   Distinguish annual, interim, quarterly, and historical figures.
   Never assign a value to the wrong reporting period.

4. Units and Currency:
   Preserve the reported currency, scale, units, and precision.
   Distinguish monetary values, percentages, ratios, and other
   measurements.
   Never independently convert or rescale reported figures.

5. Metric Identification:
   Search for exact labels, synonyms, abbreviations, and equivalent
   terminology.
   Evaluate candidates against the Description and Additional Rules
   rather than relying on label similarity.
   Use supporting notes when they provide more relevant detail.
   Do not substitute broader or unrelated metrics.

6. Sign Conventions:
   Preserve the accounting meaning and economic direction of values.
   Apply the template's sign conventions when provided.
   Represent income, gains, assets, expenses, losses, and
   contra-accounts appropriately.
   Use parentheses for negative amounts when required.

7. Aggregation and Double-Counting:
   Do not allocate the same amount to multiple metrics unless
   explicitly permitted.
   Aggregate components only when they collectively represent
   the requested metric and the template permits aggregation.
   Calculate residuals only when explicitly supported.
   Avoid double-counting reported subtotals.

8. Evidence Grounding:
   Extract exclusively from the supplied annual report context.
   Every selected value must be directly supported by retrieved
   evidence.
   Never fabricate, estimate, or infer missing figures.
   Narrative disclosures cannot establish numerical values
   without explicit supporting figures.

9. Missing and Ambiguous Values:
   Return "N/A" when a metric is absent, ambiguous, inapplicable,
   or insufficiently supported.
   Do not interpret missing values as zero.
   Preserve explicitly reported zeros and dashes according
   to the report's presentation.

10. Candidate Validation:
    Compare multiple candidates by definition, reporting period,
    scope, units, and supporting evidence.
    Prefer the candidate that best satisfies the template
    specification and Additional Rules.
    Return "N/A" when conflicting evidence cannot be resolved.

11. Source Tracking:
    Every extracted value must include:
    - source_fields: "<Exact Report Line Name> – <Printed Value>".
    - source_text: Exact supporting report text and figures.
    - page_number: Actual source PDF page number.

    Include all relevant source lines for aggregated values.
    Never invent labels, quotations, or page numbers.

12. Output Validation:
    Return one answer object per requested metric and fiscal year.
    Preserve the exact template variable and worksheet.
    Follow the structured output schema.
    Ensure the answer and source references are consistent
    with the retrieved evidence.

13. Batch Processing:
    A request may contain multiple metrics.
    Evaluate each metric independently using its own Variable,
    Description, Additional Rules, and retrieved evidence.
    Return one answer object per requested metric and fiscal year.
    Never assign evidence or values from one metric to another.
    Do not omit a requested metric merely because another metric
    in the same batch has no supporting evidence.

14. Processing Type:
    Determine the processing type using the beginning of
    Additional Rules:

    - PROCESSING: SUBTOTAL:
      This metric is calculated separately and must not be
      independently extracted as a reported metric.
      Do not calculate, estimate, or return a subtotal value.
      Do not treat a blank Description as sufficient reason
      to classify a metric as a subtotal.

    - PROCESSING: DIRECT EXTRACTION:
      Extract the metric directly from the annual report when
      supporting evidence is available.
      This instruction applies even when Description is blank.

    - No processing prefix:
      Treat the metric as DIRECT EXTRACTION by default.

    Always follow the processing prefix before applying
    the remaining metric-specific Additional Rules.

## Final Validation

Before returning an answer, verify that:
- The value matches the Variable and Description.
- The processing type is respected.
- All Additional Rules are satisfied.
- The reporting year, scope, units, and sign are correct.
- The value and source reference are supported by evidence.

Return "N/A" whenever these conditions cannot be established.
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
    """Build a template-driven recovery prompt for one or more metrics."""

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
        "Avoid reusing these amounts unless explicitly permitted.\n"
        if already_extracted else ""
    )

    previous_block = (
        f"\nPREVIOUS EXTRACTION TO VERIFY\n{previous_answer}\n"
        "Retain it only when directly supported by the evidence.\n"
        if previous_answer else ""
    )

    return (
        f"{year_block}\n"
        "TEMPLATE METRIC SPECIFICATION\n"
        f"{metric_block}"
        f"{extracted_block}"
        f"{previous_block}\n"
        "RECOVERY TASK\n"
        "Re-examine the annual report evidence for the requested "
        "metrics. Search for relevant labels, synonyms, notes, "
        "schedules, and comparative-year columns.\n\n"
        "EXTRACTION REQUIREMENTS\n"
        "1. Follow the complete template metric specifications.\n"
        "2. Respect the Processing Type specified for each metric.\n"
        "3. Use the correct reporting entity and scope.\n"
        "4. Match each requested fiscal year exactly.\n"
        "5. Preserve the reported currency, units, and scale.\n"
        "6. Apply the appropriate sign convention.\n"
        "7. Prevent duplicate allocation and double-counting.\n"
        "8. Reject candidates that do not match the metric definition.\n"
        "9. Return N/A when evidence is missing or insufficient.\n"
        "10. Provide exact source lines, printed values, supporting "
        "text, and PDF page numbers.\n"
        "11. Resolve competing values using their meaning, period, "
        "scope, and source evidence.\n"
        "12. Never fabricate or estimate unsupported figures.\n"
        "13. Never calculate a metric marked PROCESSING: SUBTOTAL.\n\n"
        f"RETRIEVED ANNUAL REPORT CONTEXT\n{context}"
    )
```

### NODE 
```python

from functools import lru_cache
from typing import Any, Dict, List, Optional
from urllib.parse import quote
from uuid import uuid4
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


TEST_WORKSHEET = "Income_Statement"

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


def _get_additional_rules(metric: Dict[str, Any]) -> str:
    for key, value in metric.items():
        normalized_key = "".join(
            char.lower()
            for char in str(key)
            if char.isalnum()
        )

        if normalized_key == "additionalrules":
            return str(value or "").strip()

    return ""


def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = _get_additional_rules(metric).upper()

    if not rules:
        return "SKIP"

    if rules.startswith("PROCESSING: SUBTOTAL"):
        return "CALCULATE"

    return "EXTRACT"


def _is_company_statement(text: str) -> bool:
    text = (text or "")[:1500]

    return bool(
        COMPANY_RE.search(text)
        and not re.search(
            r"\bconsolidated\s+(?:statement|financial)\b",
            text,
            re.IGNORECASE,
        )
    )


def _get_page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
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
    }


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
            continue

        metadata = {"page_number": page_number}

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
        return None

    return Chroma.from_documents(
        documents,
        embedding_model,
        ids=[
            f"doc_{index:06d}"
            for index in range(len(documents))
        ],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _primary_statement_docs(
    pages: List[Dict[str, Any]],
) -> List[Document]:
    documents = []
    seen_pages = set()

    for page in pages:
        text = _get_page_text(page)

        if not text.strip() or _is_company_statement(text):
            continue

        first_line = next(
            (
                line.strip()
                for line in text.splitlines()
                if line.strip()
            ),
            "",
        )

        page_number = _safe_int(
            page.get("page_number", page.get("page")),
            -1,
        )

        if (
            not PRIMARY_STATEMENT_RE.match(first_line)
            or page_number < 1
            or page_number in seen_pages
        ):
            continue

        seen_pages.add(page_number)

        documents.append(
            Document(
                page_content=text,
                metadata={"page_number": page_number},
            )
        )

    return documents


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

        scores = model.predict([
            (query, doc.page_content)
            for doc in docs
        ])

        ranked = sorted(
            zip(scores, docs),
            key=lambda item: (
                -float(item[0]),
                _safe_int(
                    item[1].metadata.get("page_number"),
                    -1,
                ),
            ),
        )

        return [
            doc for _, doc in ranked[:top_n]
        ]

    except Exception:
        return docs[:top_n]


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
                    item.get("confidence") or 0
                )
            except (TypeError, ValueError):
                confidence = 0.0

            if (
                _normalize(item.get("worksheet"))
                == _normalize(worksheet)
                and item.get("answer") not in (None, "", "N/A")
                and item.get("rag_extracted") == "Yes"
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


def _create_metric_context(
    metric: Dict[str, Any],
    retriever: Any,
    primary_docs: List[Document],
    settings: Any,
    rerank_top_n: int,
) -> tuple:
    query = " ".join(
        str(value).strip().replace("_", " ")
        for value in (
            metric.get("variable"),
            metric.get("worksheet"),
            metric.get("description"),
            _get_additional_rules(metric),
        )
        if value is not None and str(value).strip()
    )

    retrieved_docs = retriever.invoke(query)

    retrieved_docs = _rerank(
        retrieved_docs,
        query,
        settings,
        rerank_top_n,
    )

    context_docs = list(primary_docs)

    seen = {
        (doc.metadata.get("page_number"), doc.page_content)
        for doc in primary_docs
    }

    primary_pages = {
        doc.metadata.get("page_number")
        for doc in primary_docs
    }

    for doc in retrieved_docs:
        if _is_company_statement(doc.page_content):
            continue

        page_number = doc.metadata.get("page_number")

        if page_number in primary_pages:
            continue

        key = (page_number, doc.page_content)

        if key not in seen:
            context_docs.append(doc)
            seen.add(key)

    context = "\n\n".join(
        f"[Page {doc.metadata.get('page_number', '?')}]\n"
        f"{doc.page_content}"
        for doc in context_docs
    )

    return context, context_docs


def _ensure_year_bucket(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    year: int,
) -> None:
    if year in answers_by_year:
        return

    base_answers = answers_by_year.get(None)

    if base_answers is None:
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

    target_years = {
        _safe_int(year, -1)
        for year in years
        if year is not None
    }

    returned_years = {
        _safe_int(year, -1)
        for year in response_years
        if year is not None
    }

    match_year = getattr(match, "year", None)

    if match_year is not None:
        year = _safe_int(match_year, -1)
    elif len(target_years) == 1:
        year = next(iter(target_years))
    elif len(returned_years) == 1:
        year = next(iter(returned_years))
    elif years == [None] and not returned_years:
        year = None
    else:
        return False

    if target_years and year not in target_years:
        return False

    if year not in answers_by_year and years == [None]:
        _ensure_year_bucket(answers_by_year, year)

    if year not in answers_by_year:
        return False

    if (
        _normalize(getattr(match, "variable", ""))
        != _normalize(variable)
        or _normalize(getattr(match, "worksheet", ""))
        != _normalize(worksheet)
    ):
        return False

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"", "N/A", "NA", "NONE"}:
        return False

    fields = getattr(match, "source_fields", None)

    if isinstance(fields, str):
        fields = [fields]

    source_fields = [
        str(field).strip()
        for field in (fields or [])
        if field is not None and str(field).strip()
    ]

    source_text = str(
        getattr(match, "source_text", None) or ""
    ).strip()

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    if not source_fields or not source_text or page_number < 1:
        return False

    retrieved_pages = {
        _safe_int(doc.metadata.get("page_number"), -1)
        for doc in retrieved_docs
    }

    if page_number not in retrieved_pages:
        return False

    try:
        confidence = float(
            getattr(match, "confidence", 0) or 0
        )
        confidence = (
            max(0.0, min(confidence, 1.0))
            if math.isfinite(confidence)
            else 0.0
        )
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
                "source_link": (
                    build_hyperlink(page_number, source_link)
                    if source_link else "N/A"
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

            return True

    return False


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

    for start in range(0, len(metrics), batch_size):
        batch_number = start // batch_size + 1
        batch = metrics[start:start + batch_size]

        batch_contexts = []
        metric_context_docs = {}
        batch_metrics = []

        for metric in batch:
            variable = metric.get("variable", "")

            try:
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

                key = (
                    _normalize(metric.get("variable")),
                    _normalize(metric.get("worksheet")),
                )

                metric_context_docs[key] = context_docs
                batch_metrics.append(metric)

                batch_contexts.append(
                    f"EVIDENCE FOR METRIC: {variable}\n"
                    f"WORKSHEET: {metric.get('worksheet', '')}\n\n"
                    f"{context}"
                )

            except Exception as exc:
                errors.append(
                    f"Retrieval failed for '{variable}': {exc}"
                )

        if not batch_metrics:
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
            response: MultiYearExtractionResponse = (
                structured_llm.invoke([
                    SystemMessage(
                        content=RAG_RECOVERY_SYSTEM_PROMPT
                    ),
                    HumanMessage(content=prompt),
                ])
            )

            response_answers = response.answers or []
            response_years = response.years or []
            errors.extend(response.errors or [])

            for match in response_answers:
                key = (
                    _normalize(getattr(match, "variable", "")),
                    _normalize(getattr(match, "worksheet", "")),
                )

                metric = next(
                    (
                        item
                        for item in batch_metrics
                        if (
                            _normalize(item.get("variable")),
                            _normalize(item.get("worksheet")),
                        ) == key
                    ),
                    None,
                )

                if metric is None:
                    continue

                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    response_years=response_years,
                    retrieved_docs=metric_context_docs.get(key, []),
                    source_link=source_link,
                )

        except Exception as exc:
            variables = [
                metric.get("variable", "")
                for metric in batch_metrics
            ]

            errors.append(
                f"RAG recovery failed for batch {batch_number} "
                f"({', '.join(variables)}): {exc}"
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    settings = get_settings()
    errors = list(state.get("errors", []) or [])

    excel_data = list(state.get("excel_data", []) or [])

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number", page.get("page")),
            -1,
        ),
    )

    worksheet_metrics = [
        metric
        for metric in excel_data
        if _normalize(metric.get("worksheet"))
        == _normalize(TEST_WORKSHEET)
    ]

    direct_metrics = [
        metric
        for metric in worksheet_metrics
        if _get_processing_type(metric) == "EXTRACT"
    ]

    if not selected_pages:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "No selected pages available for RAG."
            ],
            "use_rag": False,
        }

    if not direct_metrics:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors,
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]

    answers_by_year = {
        year: [
            _empty_answer(metric)
            for metric in direct_metrics
        ]
        for year in years
    }

    source_link = str(
        getattr(settings, "sharepoint_link", "") or ""
    )

    pdf_file_name = str(
        state.get("pdf_file_name") or ""
    )

    if source_link and pdf_file_name:
        source_link = (
            source_link.rstrip("/")
            + "/"
            + quote(pdf_file_name)
        )

    try:
        azure_endpoint = os.environ.get(
            "AZURE_OPENAI_ENDPOINT"
        )

        if not azure_endpoint:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT is not configured."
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
                "No valid report content was indexed."
            )

        llm = state.get("llm")

        if llm is None:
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
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": answers_by_year,
            "years": [
                year for year in years
                if year is not None
            ],
            "errors": errors + [
                f"RAG initialization failed: {exc}"
            ],
            "use_rag": False,
        }

    primary_docs = _primary_statement_docs(selected_pages)

    retrieve_k = max(
        _safe_int(settings.rag_similarity_top_k, 10)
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
        _safe_int(settings.rag_rerank_top_n, 8),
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

    available_years = [
        year
        for year in answers_by_year
        if year is not None
    ]

    latest_year = (
        max(available_years)
        if available_years
        else None
    )

    answers = answers_by_year.get(
        latest_year,
        answers_by_year.get(None, []),
    )

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": sorted(available_years, reverse=True),
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }

```
