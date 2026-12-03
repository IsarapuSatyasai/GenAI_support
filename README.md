```python
"""Node: RAG recovery for extraction of financial metrics

Builds a temporary in-memory Chroma index from the selected pages.
Extracts every non-formula metric. Starts all answers as N/A and
overwrites only when extraction finds a clear value in the supplied context.

Quality / confidence handling is left to the downstream confidence_refinement node.
"""

from typing import Any, Dict, List, Optional
import logging
import os
import re
import unicodedata
from uuid import uuid4
from functools import lru_cache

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
from nodes.answer_questions import detect_years

logger = logging.getLogger(__name__)

# Set to a worksheet name for limited testing, or None for full runs.
TEST_SHEET = "Income_Statement"


def _normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()


def _primary_statement_docs(pages: List[Dict[str, Any]]) -> List[Document]:
    """Keep full consolidated statement pages, excluding contents-only pages."""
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
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        page_no = page.get("page_number") or page.get("page") or -1
        if (
            len(lines) < 2
            or not title.match(lines[0])
            or re.fullmatch(r"\d+", lines[1])
            or page_no in seen
        ):
            continue
        seen.add(page_no)
        docs.append(Document(page_content=text, metadata={"page_number": page_no}))
    return docs


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = metric_meta.get("formula")
    return formula is not None and str(formula).strip() not in ("", "None", "null")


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
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    for page in selected_pages:
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
        if not text.strip():
            continue
        page_no = page.get("page_number") or page.get("page") or -1
        meta = {"page_number": page_no}
        if len(text) <= page_char_limit:
            docs.append(Document(page_content=text, metadata=meta))
        else:
            splits = recursive_splitter.create_documents([text], metadatas=[meta])
            docs.extend(splits)
    if not docs:
        return None
    return Chroma.from_documents(
        docs, embedding_model, collection_name=f"rag_recovery_{uuid4().hex}"
    )


def _rerank(
    docs: List[Document], query: str, model_name: str, top_n: int
) -> List[Document]:
    if not docs:
        return docs
    try:
        model = _reranker(model_name)
        pairs = [(query, d.page_content) for d in docs]
        scores = model.predict(pairs)
        scored = list(zip(docs, scores))
        scored.sort(
            key=lambda x: (float(x[1]), x[0].metadata.get("page_number", 0)),
            reverse=True,
        )
        return [d for d, _ in scored[:top_n]]
    except Exception:
        return sorted(
            docs,
            key=lambda d: d.metadata.get("page_number", 0),
            reverse=True,
        )[:top_n]


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
) -> None:
    """Overwrite an N/A slot when the model returns a non-empty value."""
    match_var = getattr(match, "variable", None)
    match_ws = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)
    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return
    if _normalize_name(match_var) != _normalize_name(metric.get("variable")):
        return
    if _normalize_name(match_ws) != _normalize_name(metric.get("worksheet")):
        return

    raw_answer = str(getattr(match, "answer", "") or "").strip()
    if raw_answer.upper() in ("N/A", "NA", "", "NONE"):
        return

    try:
        confidence = float(getattr(match, "confidence", 0) or 0)
    except (TypeError, ValueError):
        confidence = 0.0

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable")) == _normalize_name(match_var)
            and _normalize_name(item.get("worksheet")) == _normalize_name(match_ws)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = raw_answer
            item["confidence"] = confidence
            item["source_fields"] = list(getattr(match, "source_fields", None) or [])
            item["source_heading"] = getattr(match, "source_heading", None)
            item["source_text"] = getattr(match, "source_text", None) or ""
            item["page_number"] = getattr(match, "page_number", -1) or -1
            item["formula"] = metric.get("formula")
            item["source_link"] = "RAG"
            item["rag_extracted"] = "Yes"
            item["retrieved_chunks"] = [
                {
                    "page_number": d.metadata.get("page_number", -1),
                    "content": d.page_content,
                }
                for d in retrieved_docs
            ]
            break


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])
    selected_pages = list(state.get("selected_pages", []) or [])
    errors = list(state.get("errors", []) or [])

    if TEST_SHEET:
        excel_data = [m for m in excel_data if m.get("worksheet") == TEST_SHEET]

    selected_pages = sorted(
        selected_pages,
        key=lambda p: p.get("page_number", 0),
        reverse=True,
    )

    if not selected_pages:
        empty = [_empty_answer(m) for m in excel_data]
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
        year: [_empty_answer(m) for m in excel_data] for year in years
    }

    to_extract = [m for m in excel_data if not _has_formula(m)]
    if not to_extract:
        latest = years[0] if years else None
        answers = answers_by_year.get(latest, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [y for y in years if y is not None],
            "use_rag": False,
            "errors": errors,
        }

    settings = get_settings()
    chunk_size = settings.rag_chunk_size
    chunk_overlap = settings.rag_chunk_overlap
    top_k = settings.rag_similarity_top_k
    page_char_limit = getattr(settings, "rag_page_char_limit", 4000)
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_top_n = settings.rag_rerank_top_n
    rerank_model = settings.rag_rerank_model

    try:
        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION", settings.azure_openai_api_version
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
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    except Exception as exc:
        return {
            "errors": errors + [f"Failed to build index: {exc}"],
            "use_rag": False,
        }

    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=settings.llm_top_p,
    )
    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )

    primary_docs = _primary_statement_docs(selected_pages)
    primary_pages = {d.metadata["page_number"] for d in primary_docs}

    for metric in to_extract:
        var = metric.get("variable")
        desc = metric.get("description") or ""
        query = " ".join(part for part in [var, desc] if part).strip() or str(var)

        user_metrics = [
            {
                "worksheet": metric.get("worksheet"),
                "variable": var,
                "description": desc,
                "formula": metric.get("formula"),
            }
        ]
        user_prompt = get_user_prompt(user_metrics)

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = _rerank(docs, query, rerank_model, rerank_top_n)

            # Always keep primary statement pages in context.
            context_docs: List[Document] = list(primary_docs)
            seen = set()
            for doc in docs:
                key = (doc.metadata.get("page_number"), doc.page_content)
                if key[0] in primary_pages or key in seen:
                    continue
                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
                for d in context_docs
            )

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(user_prompt, years, context)
                ),
            ]
            response: MultiYearExtractionResponse = structured_llm.invoke(messages)
            errors.extend(response.errors or [])

            for match in response.answers or []:
                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    retrieved_docs=docs,
                )

        except Exception as exc:
            errors.append(f"rag_recovery metric '{var}' error: {exc}")
            logger.exception("rag_recovery failed for %s", var)

    latest = years[0] if years else None
    answers = answers_by_year.get(latest, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [y for y in years if y is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```

```python
"""RAG recovery prompts — extraction only (no separate validation pass)."""

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs.
Use ONLY the supplied document context. Do not invent, extrapolate, or use external knowledge.

## Core rules

1. Return one answer object per requested metric per comparative year present in the context.
2. Prefer consolidated statements and consolidated notes. Ignore parent/standalone figures when consolidated figures exist.
3. Prefer the face of the primary statements (income statement, balance sheet, cash flow, changes in equity) over note breakdowns when both exist.
4. When several similar lines exist, pick the one on the main statement that most closely matches the metric name and Description.
5. For every requested variable always return an answer:
   - Found: answer, confidence, page_number, source_fields, formula (only if residual), source_heading, source_text.
   - Not found or unclear: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
6. Never assign the same reported amount to unrelated metrics.
7. Never force a match. If the line is weak, partial, or only thematically related, return N/A.

## Valid match

Return a value only when the context has a clear, separately disclosed line that satisfies the variable Description.

Return N/A when:
- The match is weak, forced, or loosely related.
- Only a broad total/subtotal is available for a specific component metric.
- The figure is from the wrong statement type (e.g. cash-flow working-capital movement for an income-statement item).
- Only parent/standalone figures exist when consolidated is required.
- The variable has a Formula in the template (leave formula-driven rows as N/A).

## Sign convention

- Income statement: costs, expenses, losses, depreciation, amortisation, impairments, interest paid, taxes → parentheses, e.g. "(1,234)". Revenue, income, gains, interest received → positive, e.g. "1,234".
- Other worksheets: keep the sign as printed.
- Never use a minus sign; use parentheses for negatives.
- A dash on an existing line means zero → "0".
- Formula operands are positive magnitudes; direction only via + and -.

## Template variables

Each variable provides: name, Description, and optional Formula.
Follow the Description exactly for inclusion/exclusion and special handling.
If Formula is present → answer = "N/A"; keep the formula field as given.
If no line satisfies the Description → answer = "N/A".

## Allocation

- One reported amount maps to at most one template variable.
- Prefer a clear, separately captioned line over any residual.
- Use a residual only when components are already allocated and a true remainder exists; record it in formula using printed amounts only (e.g. "X - Y - Z").
- Numbered sub-lines come only from separately captioned lines on the face of the primary statement. Do not split one total into sub-lines. Do not use segment/disaggregation note tables for these lines.
- Cash-flow working-capital movements are never income-statement values.
- Exceptional/non-recurring items only when the report explicitly labels them as such.
- Template subtotals are calculated by the template; prefer N/A over copying a reported subtotal into a component variable.
- Absence is a valid answer when evidence is not clear.

## Output

Return a single JSON object matching the MultiYearExtractionResponse schema.
No text outside the JSON.
For found values always set page_number (from chunk metadata/header, or -1), source_heading, and source_text.
Set confidence to reflect how clear and direct the match is (exact primary-statement line is high; ambiguous or inferred is low or N/A).
"""


def build_rag_recovery_user_prompt(
    user_prompt: str, years: list, context: str
) -> str:
    return (
        f"Extract the following variables:\n{user_prompt}\n\n"
        f"Return one answer object for each year in: {years}.\n"
        "Follow each variable's Description exactly.\n"
        "Return N/A when a Formula is present or when the context does not "
        "contain a clear matching line.\n"
        "Do not reuse the same number across unrelated metrics.\n"
        "Use only the document context below.\n\n"
        f"Document context:\n{context}"
    )
```

```python
"""Create template-aligned Excel output."""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_writer import excel_write


def _safe_source_fields(val):
    if isinstance(val, (list, tuple)):
        return list(val)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    return [str(val)]


def _safe_text(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val)


def _format_rag_chunks(chunks) -> str:
    """Turn retrieved_chunks into readable text for Excel."""
    if not chunks:
        return ""
    if isinstance(chunks, str):
        return chunks

    parts = []
    for i, chunk in enumerate(chunks, 1):
        if isinstance(chunk, dict):
            page = chunk.get("page_number", "?")
            content = (chunk.get("content") or "").strip()
        else:
            page = "?"
            content = str(chunk).strip()
        if not content:
            continue
        if len(content) > 1500:
            content = content[:1500] + "…"
        parts.append(f"[Chunk {i} | Page {page}]\n{content}")

    return "\n\n---\n\n".join(parts)


def _format_rag_chunk_pages(chunks) -> str:
    """Compact page list for a separate column."""
    if not chunks or not isinstance(chunks, (list, tuple)):
        return ""
    pages = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            page = chunk.get("page_number")
            if page is not None and page != -1:
                pages.append(str(page))
    seen = set()
    ordered = []
    for p in pages:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ", ".join(ordered)


def create_excel_output(state: FinancialGraphState):
    excel_data = state.get("excel_data", [])
    answers = state.get("answers", [])
    output_path = state.get("output_path", "")
    pdf_file_name = state.get("pdf_file_name", "")
    errors = list(state.get("errors", []))

    if not excel_data:
        return {
            "output_excel": "",
            "comparison_excel": "",
            "errors": errors + ["No template metrics available for Excel output."],
        }

    output_name = (
        pdf_file_name.removeprefix("InputData").removesuffix(".pdf") + ".xlsx"
    )
    output_excel = output_path.rstrip("/") + "/" + output_name

    comparison_name = (
        pdf_file_name.removeprefix("InputData").removesuffix(".pdf")
        + "-page-selection.xlsx"
    )
    comparison_excel = output_path.rstrip("/") + "/" + comparison_name

    years = sorted(
        [y for y in state.get("years", []) if y is not None],
        reverse=True,
    )
    answers_by_year = state.get("answers_by_year", {})

    if not years and answers:
        years = [None]

    worksheet_dict = {}

    for metric in excel_data:
        worksheet = metric["worksheet"]
        variable = metric["variable"]

        row = {"variable": variable}

        for year in years:
            year_answers = answers_by_year.get(year, [])
            match = next(
                (a for a in year_answers if a.get("variable") == variable),
                {},
            )
            prefix = f"{year}_" if year is not None else ""

            # Prefer retrieved_chunks (from rag_recovery); fall back to legacy rag_chunk
            chunks = match.get("retrieved_chunks")
            if chunks is None:
                chunks = match.get("rag_chunk")

            row[f"{prefix}answer"] = match.get("answer", "N/A")
            row[f"{prefix}confidence"] = match.get("confidence", 0.0)
            row[f"{prefix}page_number"] = match.get("page_number", -1)
            row[f"{prefix}source_fields"] = _safe_source_fields(match.get("source_fields"))
            row[f"{prefix}formula"] = _safe_text(match.get("formula"))
            row[f"{prefix}source_link"] = _safe_text(match.get("source_link") or "N/A")
            row[f"{prefix}RAG_extracted"] = match.get("rag_extracted", "No")
            row[f"{prefix}rag_chunk_pages"] = _format_rag_chunk_pages(chunks)
            row[f"{prefix}rag_chunk"] = _format_rag_chunks(chunks)
            row[f"{prefix}source_text"] = _safe_text(match.get("source_text"))
            row[f"{prefix}source_heading"] = _safe_text(match.get("source_heading"))

        worksheet_dict.setdefault(worksheet, []).append(row)

    worksheet_dict = {
        worksheet: pd.DataFrame(rows)
        for worksheet, rows in worksheet_dict.items()
    }

    selected_numbers = {p.get("page_number") for p in state.get("selected_pages", [])}
    page_rows = []
    for page in state.get("pdf_pages", []):
        page_number = page.get("page_number")
        page_rows.append({
            "Page Number": page_number,
            "Selected": "Selected" if page_number in selected_numbers else "Not Selected",
            "Exact Reason": page.get("selection_reason", "Selection evidence was not recorded."),
        })
    comparison_dict = {
        "Page Selection": pd.DataFrame(
            page_rows, columns=["Page Number", "Selected", "Exact Reason"]
        )
    }

    try:
        print(f"Creating Excel output: {output_excel}")
        print(f"Template metrics: {len(excel_data)}")
        print(f"Years: {years}")
        print(f"Worksheets: {list(worksheet_dict.keys())}")

        status = excel_write(
            dataframes=worksheet_dict,
            output_path=output_excel,
        )

        comparison_status = excel_write(
            dataframes=comparison_dict,
            output_path=comparison_excel,
        )

        return {
            "output_excel": status,
            "comparison_excel": comparison_status,
            "errors": errors,
        }

    except Exception as exc:
        error = f"Error writing excel file: {exc}"
        print(error)
        return {
            "output_excel": "",
            "comparison_excel": "",
            "errors": errors + [error],
        }
```
