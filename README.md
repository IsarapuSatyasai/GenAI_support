### RAG_RECOVERY_NODE
```python
import json
import logging
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from config import get_settings
from custom_lcel_components.chunk import base_chunker
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.llm import create_llm
from custom_lcel_components.postretrieval import (
    create_context_from_chunks,
    rerank_chunks,
)
from custom_lcel_components.retrieval import retrieve_from_llama_store
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import detect_years, normalize_answer_sign
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)
from prompts.user_prompt import get_user_prompt

logger = logging.getLogger(__name__)

TEST_WORKSHEET = "Income_Statement"

COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)

COMPANY_SECTION_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|"
    r"comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)

CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)

PRIMARY_STATEMENT_RE = re.compile(
    r"\bconsolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|"
    r"balance\s+sheets?)\b",
    re.IGNORECASE,
)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return default


def _normalize(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _page_number(page: Dict[str, Any]) -> int:
    return _safe_int(
        page.get("page_number", page.get("page")),
        -1,
    )


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        COMPANY_STATEMENT_RE.search(head)
        and not CONSOLIDATED_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    has_consolidated = any(
        CONSOLIDATED_RE.search(_page_text(page)[:1500])
        for page in pages
    )

    if not has_consolidated:
        return [
            page for page in pages
            if not _is_company_statement(_page_text(page))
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

        if in_company_section or _is_company_statement(text):
            continue

        filtered.append(page)

    return filtered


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


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    parts = [
        str(metric.get("variable") or "").replace("_", " "),
        str(metric.get("worksheet") or "").replace("_", " "),
        str(metric.get("description") or ""),
        f"Formula: {metric.get('formula') or ''}",
        f"Remarks: {metric.get('remarks') or ''}",
    ]
    return " ".join(part.strip() for part in parts if part.strip())


def _build_documents(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    documents = []

    for page in pages:
        text = _page_text(page).strip()
        page_number = _page_number(page)

        if not text:
            continue

        categories = page.get("categories") or []
        if isinstance(categories, list):
            categories = ",".join(str(value) for value in categories)

        metadata = {
            "page_no": str(page_number),
            "page_number": page_number,
            "source": str(page.get("source") or "annual_report"),
            "categories": str(categories),
            "chunk_type": "financial_page",
        }

        documents.append({
            "text": text,
            "metadata": json.dumps(metadata, ensure_ascii=False),
        })

    return documents


def _prepare_primary_context(
    pages: List[Dict[str, Any]],
) -> str:
    primary_pages = [
        page for page in pages
        if PRIMARY_STATEMENT_RE.search(_page_text(page)[:2500])
    ]

    return "\n\n".join(
        f"[Primary financial statement; page {_page_number(page)}]\n"
        f"{_page_text(page)}"
        for page in primary_pages
    )


def _build_index_chain(
    collection_name: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
):
    chunk_step = RunnableLambda(base_chunker).bind(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        remove_duplicates=True,
    )

    index_step = RunnableLambda(index_chunks_llama).bind(
        embedding_model_name=embedding_model,
        sentence_window_retrieval=False,
    )

    return (
        RunnablePassthrough.assign(
            chunks=RunnableLambda(lambda value: value["documents"])
            | chunk_step
        )
        | RunnableLambda(
            lambda value: {
                "collection_name": collection_name,
                "chunks": value["chunks"],
            }
        )
        | index_step
    )


def _build_retrieval_chain(
    embedding_model: str,
    similarity_top_k: int,
    rerank_top_n: int,
    rerank_model: str,
):
    retrieval_step = RunnablePassthrough.assign(
        retrieved_chunks=RunnableLambda(
            retrieve_from_llama_store
        ).bind(
            embedding_model_name=embedding_model,
            similarity_top_k=similarity_top_k,
            hybrid_search_args=None,
        )
    )

    rerank_step = RunnablePassthrough.assign(
        retrieved_chunks=RunnableLambda(rerank_chunks).bind(
            top_n=rerank_top_n,
            model_name=rerank_model,
        )
    )

    context_step = RunnablePassthrough.assign(
        context=RunnableLambda(create_context_from_chunks)
    )

    return retrieval_step | rerank_step | context_step


def _build_llm(settings: Any):
    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )

    try:
        return llm.bind(temperature=0.0, seed=42)
    except Exception:
        return llm.bind(temperature=0.0)


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        entries = [
            f"{item.get('variable')}={item.get('answer')}"
            for item in items
            if (
                item.get("worksheet") == worksheet
                and item.get("answer") not in (None, "", "N/A")
                and _safe_float(item.get("confidence")) >= 0.85
            )
        ]

        if entries:
            lines.append(f"{year}: " + "; ".join(entries))

    return "\n".join(lines)


def _format_source_fields(
    fields: Any,
    answer: str,
) -> List[str]:
    output = []

    for field in fields or []:
        value = str(field).strip()
        if not value:
            continue

        if (
            answer
            and answer.upper() not in {"N/A", "NA", "NONE"}
            and len(fields or []) == 1
            and not re.search(r"\d", value)
        ):
            value = f"{value} – {answer}"

        output.append(value)

    return output


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_chunks: List[Dict[str, Any]],
    source_link: str,
) -> None:
    variable = getattr(match, "variable", None)
    worksheet = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)

    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return

    if _normalize(variable) != _normalize(metric.get("variable")):
        return

    if _normalize(worksheet) != _normalize(metric.get("worksheet")):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"N/A", "NA", "", "NONE"}:
        return

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    for item in answers_by_year[year]:
        if (
            _normalize(item.get("variable")) == _normalize(variable)
            and _normalize(item.get("worksheet")) == _normalize(worksheet)
            and item.get("answer") == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": _safe_float(
                    getattr(match, "confidence", 0.0)
                ),
                "source_fields": _format_source_fields(
                    getattr(match, "source_fields", None),
                    str(answer),
                ),
                "source_heading": getattr(
                    match, "source_heading", None
                ),
                "source_text": getattr(match, "source_text", None) or "",
                "page_number": page_number,
                "formula": metric.get("formula"),
                "source_link": (
                    f"{source_link}#page={page_number}"
                    if page_number >= 0 else "N/A"
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": retrieved_chunks,
            })
            break


def _missing_years(
    metric: Dict[str, Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> List[Any]:
    missing = []

    for year, items in answers_by_year.items():
        match = next(
            (
                item for item in items
                if (
                    _normalize(item.get("worksheet"))
                    == _normalize(metric.get("worksheet"))
                    and _normalize(item.get("variable"))
                    == _normalize(metric.get("variable"))
                )
            ),
            None,
        )

        if (
            match is None
            or str(match.get("answer") or "").upper()
            in {"", "N/A", "NA", "NONE"}
        ):
            missing.append(year)

    return missing


def _run_metric_pass(
    metrics: List[Dict[str, Any]],
    excel_data: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    retrieval_chain: Any,
    collection_name: str,
    structured_llm: Any,
    primary_context: str,
    source_link: str,
    errors: List[str],
    retry_years: Optional[Dict[Tuple[str, str], List[Any]]] = None,
) -> None:
    for metric in metrics:
        variable = metric.get("variable") or ""
        worksheet = metric.get("worksheet") or ""
        key = (str(worksheet), str(variable))

        metric_years = (
            retry_years.get(key, years)
            if retry_years is not None
            else years
        )

        query = _build_retrieval_query(metric)

        try:
            result = retrieval_chain.invoke({
                "question": query,
                "collection_name": collection_name,
            })

            retrieved_chunks = result.get("retrieved_chunks", [])
            context = "\n\n".join(
                part for part in (
                    primary_context,
                    result.get("context", ""),
                )
                if part
            )

            prompt = build_rag_recovery_user_prompt(
                user_prompt=get_user_prompt([metric]),
                years=metric_years,
                context=context,
                excel_data=excel_data,
                worksheet=worksheet,
                already_extracted=_format_already_extracted(
                    answers_by_year,
                    worksheet,
                ),
                metric=metric,
            )

            response: MultiYearExtractionResponse = structured_llm.invoke([
                ("system", RAG_RECOVERY_SYSTEM_PROMPT),
                ("human", prompt),
            ])

            errors.extend(response.errors or [])

            for match in response.answers or []:
                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=metric_years,
                    retrieved_chunks=retrieved_chunks,
                    source_link=source_link,
                )

        except Exception as exc:
            logger.exception(
                "RAG extraction failed for metric %s",
                variable,
            )
            errors.append(
                f"rag_recovery metric '{variable}' error: {exc}"
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    settings = get_settings()
    errors = list(state.get("errors", []) or [])

    template_data = list(state.get("excel_data", []) or [])

    if TEST_WORKSHEET:
        template_data = [
            item for item in template_data
            if item.get("worksheet") == TEST_WORKSHEET
        ]

    excel_data = [
        item for item in template_data
        if (
            item.get("variable")
            and str(item.get("variable")).strip().casefold()
            not in {"table_name", "table_description"}
        )
    ]

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=_page_number,
    )
    selected_pages = _filter_consolidated_pages(selected_pages)

    if not selected_pages:
        empty = [_empty_answer(metric) for metric in excel_data]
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

    answers_by_year = {
        year: [_empty_answer(metric) for metric in excel_data]
        for year in years
    }

    metrics = sorted(
        excel_data,
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id")),
            str(metric.get("variable") or ""),
        ),
    )

    if not metrics:
        answers = answers_by_year.get(years[0], [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    try:
        documents = _build_documents(selected_pages)

        if not documents:
            raise ValueError("No usable report documents were prepared.")

        collection_name = f"rag_recovery_{uuid4().hex[:20]}"

        chunk_size = _safe_int(settings.rag_chunk_size, 2000)
        chunk_overlap = _safe_int(settings.rag_chunk_overlap, 200)
        top_k = max(_safe_int(settings.rag_similarity_top_k, 10), 1)
        rerank_top_n = max(
            _safe_int(settings.rag_rerank_top_n, 8),
            1,
        )
        retrieve_k = max(top_k * 2, 20)

        embedding_model = settings.rag_embedding_model

        index_chain = _build_index_chain(
            collection_name=collection_name,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        index_chain.invoke({"documents": documents})

        retrieval_chain = _build_retrieval_chain(
            embedding_model=embedding_model,
            similarity_top_k=retrieve_k,
            rerank_top_n=rerank_top_n,
            rerank_model=settings.rag_rerank_model,
        )

        structured_llm = (
            _build_llm(settings)
            .with_structured_output(MultiYearExtractionResponse)
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )

        primary_context = _prepare_primary_context(selected_pages)

    except Exception as exc:
        logger.exception("RAG indexing or chain initialization failed")
        return {
            "errors": errors + [
                f"Failed to prepare or index report pages: {exc}"
            ],
            "use_rag": False,
        }

    source_link = (
        str(getattr(settings, "sharepoint_link", "") or "")
        + str(state.get("pdf_file_name", "")).replace(" ", "%20")
    )

    _run_metric_pass(
        metrics=metrics,
        excel_data=excel_data,
        years=years,
        answers_by_year=answers_by_year,
        retrieval_chain=retrieval_chain,
        collection_name=collection_name,
        structured_llm=structured_llm,
        primary_context=primary_context,
        source_link=source_link,
        errors=errors,
    )

    retry_metrics = []
    retry_years = {}

    for metric in metrics:
        missing = _missing_years(metric, answers_by_year)

        if missing:
            retry_metrics.append(metric)
            retry_years[
                (
                    str(metric.get("worksheet") or ""),
                    str(metric.get("variable") or ""),
                )
            ] = missing

    if retry_metrics:
        _run_metric_pass(
            metrics=retry_metrics,
            excel_data=excel_data,
            years=years,
            answers_by_year=answers_by_year,
            retrieval_chain=retrieval_chain,
            collection_name=collection_name,
            structured_llm=structured_llm,
            primary_context=primary_context,
            source_link=source_link,
            errors=errors,
            retry_years=retry_years,
        )

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": collection_name,
    }
```
