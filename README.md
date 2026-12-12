### rag_recovery_prompt
```python

"""Generic RAG recovery prompts for financial metric extraction."""

from typing import Any, Dict, List, Optional, Union

from prompts.system_prompt import SYSTEM_PROMPT


RAG_RECOVERY_SYSTEM_PROMPT = (
    SYSTEM_PROMPT.replace(
        "ExtractionResponse schema",
        "MultiYearExtractionResponse schema",
    )
    + """

## RAG Recovery Instructions

1. Use only the retrieved financial-report chunks as evidence.
2. Follow the metric Description to establish its accounting meaning,
   inclusions, exclusions and classification.
3. Apply the template Additional Rules as supplementary, mandatory
   instructions for mapping, source selection and special handling.
4. Use both Description and Additional Rules. Do not ignore either.
5. If Description and Additional Rules conflict or are ambiguous,
   do not invent an interpretation. Return N/A when the correct
   classification cannot be established.
6. Search the retrieved chunks for relevant statement lines,
   accounting synonyms, supporting notes and comparative-year values.
7. Prefer the face of the primary consolidated statements over notes
   when both contain a suitable reported line, following the system
   prompt and the metric's Additional Rules.
8. Do not reuse an amount allocated to another metric unless the
   Additional Rules explicitly permit a residual or shared allocation.
9. Every extracted value must be supported by the retrieved context.
   Do not use conversation history or previously extracted values
   as evidence for a new extraction.
10. Provide the exact source line, printed value, source heading,
    supporting source text and PDF page number.
11. Return N/A when the retrieved evidence does not support the metric.
12. Formula-driven rows must remain N/A for downstream calculation.

Return the structured output matching MultiYearExtractionResponse.
Do not include explanations outside the structured response.
"""
)


def get_template_additional_rules(
    metric: Dict[str, Any],
) -> str:
    """Read Additional Rules directly from a template metric."""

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


def build_rag_recovery_user_prompt(
    *,
    worksheet: str,
    variable: str,
    description: str,
    additional_rules: Optional[Union[str, List[str]]],
    years: List[Optional[int]],
    context: str,
    formula: Optional[str] = None,
    already_extracted: str = "",
    priority: Optional[str] = None,
) -> str:
    """Build a generic recovery prompt for one template metric."""

    if isinstance(additional_rules, list):
        rules = "\n".join(
            str(rule).strip()
            for rule in additional_rules
            if str(rule).strip()
        )
    else:
        rules = str(additional_rules or "").strip()

    valid_years = [
        year for year in years
        if year is not None
    ]

    if valid_years:
        year_instruction = (
            f"Requested fiscal years: {valid_years}. "
            "Return one answer object per metric per year."
        )
    else:
        year_instruction = (
            "Extract the most recent clearly identified fiscal period. "
            "Do not invent a reporting year."
        )

    if formula and str(formula).strip():
        formula_instruction = (
            f"Formula: {formula}\n"
            "This is a formula-driven template row. Return N/A "
            "and preserve the formula for downstream calculation."
        )
    else:
        formula_instruction = (
            "Formula: None. Extract only a directly supported "
            "reported value."
        )

    if rules:
        rules_instruction = rules
    else:
        rules_instruction = (
            "No Additional Rules were supplied. Follow the metric "
            "Description and the generic system prompt."
        )

    extracted_instruction = ""
    if already_extracted:
        extracted_instruction = f"""
PREVIOUSLY EXTRACTED METRICS
{already_extracted}

Use this information only to avoid duplicate allocation.
It is not source evidence for the current metric.
"""

    priority_instruction = (
        f"Extraction priority: {priority}\n"
        if priority
        else ""
    )

    return f"""
RECOVERY TASK

Extract the requested financial metric from the retrieved report chunks.
Follow the generic RAG system prompt and the template instructions.

{year_instruction}

TEMPLATE METRIC

Worksheet: {worksheet}
Variable: {variable}

Description:
{description or "No Description supplied."}

Additional Rules:
{rules_instruction}

{formula_instruction}
{priority_instruction}

EXTRACTION REQUIREMENTS

1. Use the Description to understand the accounting meaning of the metric.
2. Apply the Additional Rules to determine the required mapping,
   inclusions, exclusions and special handling.
3. Use both Description and Additional Rules when retrieving and
   evaluating source evidence.
4. Match the requested fiscal years with the correct report columns.
5. Preserve the currency, reporting unit and printed scale.
6. Apply the sign convention from the system prompt.
7. Do not allocate the same source amount to unrelated metrics.
8. Perform calculations only when permitted by the template rules.
9. Do not independently calculate formula-driven rows.
10. Return N/A rather than using weak or unrelated matches.
11. For extracted values, provide:
    - Exact source line and printed value in source_fields.
    - Source heading.
    - Verbatim supporting source_text.
    - Correct PDF page number.
12. Ensure the selected amount and its accounting classification
    are supported by the retrieved chunks.

{extracted_instruction}

RETRIEVED FINANCIAL REPORT CONTEXT

{context or "No relevant chunks retrieved. Return N/A."}
""".strip()

```

### rag_recovery_node
```python
"""Chroma-based RAG recovery for financial metric extraction."""

from functools import lru_cache
from typing import Any, Dict, List, Optional
from uuid import uuid4
import logging
import math
import os
import re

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
from nodes.answer_questions import build_hyperlink, detect_years
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)


logger = logging.getLogger(__name__)

TEST_WORKSHEET = None

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)

COMPANY_SECTION_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+"
    r"(?:financial\s+position|comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)

CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)

CALCULATED_METRICS = {
    "gross income",
    "sustainable ebitda",
    "ebitda",
    "ebit",
    "ebt",
    "net income before extraordinaries",
    "net income",
    "dividends and adjustments",
}


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _normalize(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _page_text(page: Dict[str, Any]) -> str:
    return (
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _page_number(page: Dict[str, Any]) -> int:
    value = page.get("page_number")
    if value is None:
        value = page.get("page")
    return _safe_int(value)


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone company statements when consolidated statements exist."""

    has_consolidated = any(
        CONSOLIDATED_RE.search(_page_text(page)[:1500])
        for page in pages
    )

    if not has_consolidated:
        return [
            page for page in pages
            if not COMPANY_STATEMENT_RE.search(
                _page_text(page)[:1500]
            )
        ]

    filtered = []
    in_company_section = False

    for page in pages:
        text = _page_text(page)
        head = text[:1500]

        if (
            COMPANY_SECTION_RE.search(head)
            and not CONSOLIDATED_RE.search(head)
        ):
            in_company_section = True

        if in_company_section or COMPANY_STATEMENT_RE.search(head):
            continue

        filtered.append(page)

    return filtered


def _metric_additional_rules(metric: Dict[str, Any]) -> str:
    """Read Additional Rules supplied by the Excel template."""

    rules = (
        metric.get("additional_rules")
        or metric.get("Additional Rules")
        or metric.get("additional rule")
        or metric.get("remarks")
        or ""
    )

    if isinstance(rules, list):
        return "\n".join(
            str(rule).strip()
            for rule in rules
            if str(rule).strip()
        )

    return str(rules).strip()


def _is_calculated_metric(metric: Dict[str, Any]) -> bool:
    """Identify formula-driven and known calculated rows."""

    formula = metric.get("formula")

    if formula is not None and str(formula).strip().casefold() not in {
        "",
        "none",
        "null",
    }:
        return True

    return (
        metric.get("worksheet") == "Income_Statement"
        and _normalize(metric.get("variable")) in CALCULATED_METRICS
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
) -> Optional[Chroma]:
    """Build one temporary Chroma index for the selected PDF pages."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []

    for page in pages:
        text = _page_text(page).strip()

        if not text:
            continue

        metadata = {
            "page_number": _page_number(page),
            "categories": str(page.get("categories") or ""),
        }

        documents.extend(
            splitter.create_documents(
                [text],
                metadatas=[metadata],
            )
        )

    if not documents:
        return None

    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        ids=[
            f"rag_chunk_{index:06d}"
            for index in range(len(documents))
        ],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_retrieval_query(
    metric: Dict[str, Any],
    additional_rules: str,
) -> str:
    """Combine the variable, Description and Additional Rules."""

    return "\n".join(
        part
        for part in (
            f"Metric: {metric.get('variable', '')}",
            f"Worksheet: {metric.get('worksheet', '')}",
            f"Description: {metric.get('description', '')}",
            f"Additional Rules: {additional_rules}",
        )
        if part.strip()
    )


@lru_cache(maxsize=2)
def _get_reranker(model_name: str) -> CrossEncoder:
    """Load and cache the CrossEncoder model."""

    return CrossEncoder(model_name)


def _rerank_documents(
    docs: List[Document],
    query: str,
    model_name: str,
    top_n: int,
) -> List[Document]:
    """Rerank retrieved chunks using CrossEncoder relevance scores."""

    if not docs:
        return []

    try:
        reranker = _get_reranker(model_name)

        pairs = [
            (query, doc.page_content)
            for doc in docs
        ]

        scores = reranker.predict(pairs)

        ranked = sorted(
            zip(scores, docs),
            key=lambda item: float(item[0]),
            reverse=True,
        )

        return [
            doc
            for _, doc in ranked[:top_n]
        ]

    except Exception:
        logger.exception("CrossEncoder reranking failed.")
        return docs[:top_n]


def _format_context(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[PDF Page {doc.metadata.get('page_number', '?')}]\n"
        f"{doc.page_content}"
        for doc in docs
    )


def _resolve_year(value: Any, years: List[Any]) -> Any:
    """Match the returned year to an available fiscal year."""

    if value in years:
        return value

    match = YEAR_RE.search(str(value or ""))

    if match:
        candidate = int(match.group())

        for year in years:
            if _safe_int(year) == candidate:
                return year

    if len(years) == 1:
        return years[0]

    return None


def _source_is_grounded(
    source_text: str,
    page_number: int,
    docs: List[Document],
) -> bool:
    """Validate supporting text against retrieved chunks."""

    source = _normalize(source_text)

    if not source:
        return False

    page_chunks = [
        _normalize(doc.page_content)
        for doc in docs
        if _safe_int(doc.metadata.get("page_number")) == page_number
    ]

    return bool(
        page_chunks
        and source in " ".join(page_chunks)
    )


def _apply_match(
    *,
    metric: Dict[str, Any],
    match: Any,
    year: Any,
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    """Validate and align one extraction with the template."""

    if year not in answers_by_year:
        return

    if (
        _normalize(getattr(match, "variable", ""))
        != _normalize(metric.get("variable"))
        or _normalize(getattr(match, "worksheet", ""))
        != _normalize(metric.get("worksheet"))
    ):
        return

    answer = str(
        getattr(match, "answer", "") or ""
    ).strip()

    if _normalize(answer) in {"", "n/a", "na", "none"}:
        return

    page_number = _safe_int(
        getattr(match, "page_number", -1)
    )

    source_text = str(
        getattr(match, "source_text", "") or ""
    ).strip()

    source_fields = [
        str(field).strip()
        for field in (getattr(match, "source_fields", None) or [])
        if str(field).strip()
    ]

    retrieved_pages = {
        _safe_int(doc.metadata.get("page_number"))
        for doc in retrieved_docs
    }

    if page_number not in retrieved_pages:
        return

    if not source_fields or not _source_is_grounded(
        source_text,
        page_number,
        retrieved_docs,
    ):
        return

    try:
        confidence = float(
            getattr(match, "confidence", 0.0) or 0.0
        )

        if not math.isfinite(confidence):
            confidence = 0.0

        confidence = min(max(confidence, 0.0), 1.0)

    except (TypeError, ValueError):
        confidence = 0.0

    for item in answers_by_year[year]:
        if (
            _normalize(item.get("variable"))
            == _normalize(metric.get("variable"))
            and _normalize(item.get("worksheet"))
            == _normalize(metric.get("worksheet"))
            and item.get("answer") == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": confidence,
                "page_number": page_number,
                "source_fields": source_fields,
                "source_heading": getattr(
                    match,
                    "source_heading",
                    None,
                ),
                "source_text": source_text,
                "formula": metric.get("formula"),
                "source_link": build_hyperlink(
                    page_number,
                    source_link,
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            doc.metadata.get("page_number")
                        ),
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ],
            })
            break


def _build_deterministic_llm(settings: Any) -> Any:
    """Initialize the extraction LLM."""

    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )

    try:
        return llm.bind(
            temperature=0.0,
            seed=42,
        )
    except Exception:
        return llm.bind(temperature=0.0)


def rag_recovery(state: FinancialGraphState) -> dict:
    """Run Chroma retrieval, CrossEncoder reranking and metric extraction."""

    excel_data = list(state.get("excel_data", []) or [])
    errors = list(state.get("errors", []) or [])

    if TEST_WORKSHEET:
        excel_data = [
            metric for metric in excel_data
            if metric.get("worksheet") == TEST_WORKSHEET
        ]

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _page_number(page),
    )

    selected_pages = _filter_consolidated_pages(selected_pages)

    if not excel_data:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No template metrics supplied."],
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
            "errors": errors + ["No selected PDF pages supplied."],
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
            chunk_size=max(
                _safe_int(settings.rag_chunk_size, 2000),
                500,
            ),
            chunk_overlap=max(
                _safe_int(settings.rag_chunk_overlap, 200),
                0,
            ),
        )

        if vectorstore is None:
            raise ValueError("No document chunks were indexed.")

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
                year for year in years
                if year is not None
            ],
            "errors": errors + [f"RAG initialization failed: {exc}"],
            "use_rag": False,
        }

    top_k = max(
        _safe_int(settings.rag_similarity_top_k, 12),
        1,
    )

    retrieve_multiplier = max(
        _safe_int(
            getattr(settings, "rag_retrieve_multiplier", 1),
            1,
        ),
        1,
    )

    rerank_top_n = max(
        _safe_int(settings.rag_rerank_top_n, 8),
        1,
    )

    retrieve_k = max(
        top_k * retrieve_multiplier,
        rerank_top_n,
    )

    rerank_enabled = getattr(
        settings,
        "rag_rerank_enabled",
        True,
    )

    rerank_model = getattr(
        settings,
        "rag_rerank_model",
        "cross-encoder/ms-marco-MiniLM-L-2-v2",
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": retrieve_k},
    )

    for metric in excel_data:
        if _is_calculated_metric(metric):
            continue

        worksheet = metric.get("worksheet", "")
        variable = metric.get("variable", "")
        description = metric.get("description", "")
        additional_rules = _metric_additional_rules(metric)
        formula = metric.get("formula")

        query = _build_retrieval_query(
            metric,
            additional_rules,
        )

        try:
            docs = retriever.invoke(query)

            if not docs:
                errors.append(
                    f"No relevant chunks retrieved for {variable}."
                )
                continue

            if rerank_enabled:
                docs = _rerank_documents(
                    docs=docs,
                    query=query,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                )
            else:
                docs = docs[:rerank_top_n]

            context = _format_context(docs)

            if not context.strip():
                continue

            recovery_prompt = build_rag_recovery_user_prompt(
                worksheet=worksheet,
                variable=variable,
                description=description,
                additional_rules=additional_rules,
                years=years,
                context=context,
                formula=formula,
            )

            response: MultiYearExtractionResponse = (
                structured_llm.invoke([
                    SystemMessage(
                        content=RAG_RECOVERY_SYSTEM_PROMPT
                    ),
                    HumanMessage(content=recovery_prompt),
                ])
            )

            errors.extend(response.errors or [])

            for match in response.answers or []:
                year = _resolve_year(
                    getattr(match, "year", None),
                    years,
                )

                if year is None and years != [None]:
                    continue

                if year is None:
                    year = years[0]

                _apply_match(
                    metric=metric,
                    match=match,
                    year=year,
                    answers_by_year=answers_by_year,
                    retrieved_docs=docs,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(
                f"RAG extraction failed for {worksheet}.{variable}: {exc}"
            )
            logger.exception(
                "RAG extraction failed for %s.%s",
                worksheet,
                variable,
            )

    latest_year = years[0]
    latest_answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": latest_answers,
        "answers": latest_answers,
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
