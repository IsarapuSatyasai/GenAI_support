```python
"""Node: RAG recovery for all metrics.

Builds a temporary in-memory Chroma index from the selected pages.
Extracts every non-formula metric. Starts all answers as N/A and
overwrites only when validation passes and a clear value is found.
"""

from typing import Any, Dict, List, Optional
import logging
import os
from collections import defaultdict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from pydantic import BaseModel

from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from config import get_settings
from prompts.user_prompt import get_user_prompt
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    RAG_VALIDATION_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
    build_validation_prompt,
)
from models import MultiYearExtractionResponse
from nodes.answer_questions import detect_years

logger = logging.getLogger(__name__)

TEST_SHEET = "Income_Statement"  # set to None to extract all worksheets

class ValidationResponse(BaseModel):
    supported: bool
    reason: str

def _is_na(answer: Dict[str, Any]) -> bool:
    val = str(answer.get("answer", "")).strip().upper()
    try:
        conf = float(answer.get("confidence", 0) or 0)
    except (TypeError, ValueError):
        conf = 0.0
    return val in ("N/A", "NA", "", "NONE") or conf == 0.0

def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = metric_meta.get("formula")
    return formula is not None and str(formula).strip() not in ("", "None", "null")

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
        text = page.get("text") or page.get("content") or ""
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
    return Chroma.from_documents(docs, embedding_model)

def _rerank(docs: List[Document], query: str, model_name: str, top_n: int) -> List[Document]:
    if not docs:
        return docs
    try:
        model = CrossEncoder(model_name)
        pairs = [(query, d.page_content) for d in docs]
        scores = model.predict(pairs)
        scored = list(zip(docs, scores))
        scored.sort(
            key=lambda x: (float(x[1]), x[0].metadata.get("page_number", 0)),
            reverse=True
        )
        return [d for d, _ in scored[:top_n]]
    except Exception:
        return sorted(
            docs,
            key=lambda d: d.metadata.get("page_number", 0),
            reverse=True
        )[:top_n]

def _normalize_value(val: str) -> str:
    return "".join(c for c in str(val) if c.isdigit() or c in ".,-()")

def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = state.get("excel_data", [])
    selected_pages = state.get("selected_pages", [])
    errors = list(state.get("errors", []))

    if TEST_SHEET:
        excel_data = [m for m in excel_data if m.get("worksheet") == TEST_SHEET]

    selected_pages = sorted(
        selected_pages,
        key=lambda p: p.get("page_number", 0),
        reverse=True
    )

    if not selected_pages:
        empty = [
            {
                "worksheet": m.get("worksheet"),
                "variable": m.get("variable"),
                "answer": "N/A",
                "confidence": 0.0,
                "page_number": -1,
                "source_fields": [],
                "formula": m.get("formula"),
                "source_heading": None,
                "source_text": None,
            }
            for m in excel_data
        ]
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["rag_recovery skipped: no selected_pages"],
        }

    years = detect_years(selected_pages)
    if not years:
        years = [None]

    answers_by_year = {}
    for year in years:
        answers_by_year[year] = [
            {
                "worksheet": m.get("worksheet"),
                "variable": m.get("variable"),
                "answer": "N/A",
                "confidence": 0.0,
                "page_number": -1,
                "source_fields": [],
                "formula": m.get("formula"),
                "source_heading": None,
                "source_text": None,
            }
            for m in excel_data
        ]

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
        }

    settings = get_settings()
    chunk_size = settings.rag_chunk_size
    chunk_overlap = settings.rag_chunk_overlap
    top_k = settings.rag_similarity_top_k
    page_char_limit = getattr(settings, "rag_page_char_limit", 2500)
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
            selected_pages, embedding_model, chunk_size, chunk_overlap, page_char_limit
        )
        if vectorstore is None:
            return {"errors": errors + ["rag_recovery: failed to build index"]}
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    except Exception as exc:
        return {"errors": errors + [f"Failed to build index: {exc}"]}

    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=settings.llm_top_p,
    )
    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )
    validation_llm = (
        llm.with_structured_output(ValidationResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=2)
    )

    assigned_values = defaultdict(set)

    for m in to_extract:
        var = m.get("variable")
        desc = m.get("description") or ""
        query_parts = [var]
        if desc:
            query_parts.append(desc)
        query = " ".join(query_parts)

        user_metrics = [{
            "worksheet": m.get("worksheet"),
            "variable": var,
            "description": desc,
            "formula": m.get("formula"),
        }]
        user_prompt = get_user_prompt(user_metrics)

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = _rerank(docs, query, rerank_model, rerank_top_n)

            context = "\n\n".join(
                f"[Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
                for d in docs
            )

            val_messages = [
                SystemMessage(content=RAG_VALIDATION_SYSTEM_PROMPT),
                HumanMessage(content=build_validation_prompt(var, desc, context)),
            ]
            val_result = validation_llm.invoke(val_messages)
            if not val_result.supported:
                continue

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(content=build_rag_recovery_user_prompt(user_prompt, years, context)),
            ]
            response = structured_llm.invoke(messages)

            for match in response.answers:
                match_var = match.variable
                year = getattr(match, "year", None) or years[0]
                if not match_var:
                    continue

                raw_answer = str(match.answer or "").strip()
                if raw_answer.upper() in ("N/A", "NA", ""):
                    continue

                norm_val = _normalize_value(raw_answer)
                if norm_val and norm_val in assigned_values[year]:
                    continue

                for item in answers_by_year.get(year, []):
                    if item.get("variable") == match_var and item.get("answer") == "N/A":
                        item["answer"] = raw_answer
                        item["confidence"] = match.confidence or 0.65
                        item["source_fields"] = match.source_fields or []
                        item["source_text"] = match.source_text or ""
                        item["page_number"] = getattr(match, "page_number", -1)
                        item["source_link"] = "RAG"
                        item["rag_extracted"] = "Yes"
                        if norm_val:
                            assigned_values[year].add(norm_val)
                        break

        except Exception as exc:
            errors.append(f"rag_recovery metric '{var}' error: {exc}")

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
TEST_SHEET = "Income_Statement"  # set to None to extract all worksheets

def answer_questions(state: FinancialGraphState) -> dict:
    excel_data = state.get("excel_data", [])
    errors = list(state.get("errors", []))
    selected_pages = state.get("selected_pages", [])

    if TEST_SHEET:
        excel_data = [m for m in excel_data if m.get("worksheet") == TEST_SHEET]

    # ... rest of the function stays the same
```
