## 2. prompts/user_prompt.py

```python
def get_user_prompt(metrics: list) -> str:
    lines = []
    active_worksheet = ""
    for item in metrics:
        if item.get("worksheet") != active_worksheet:
            active_worksheet = item.get("worksheet", "")
            lines.append(f"\nTable: {active_worksheet}")

        parts = [f"Variable: '{item.get('variable', '')}'"]
        if item.get("description"):
            parts.append(f"Description: {item['description']}")
        if item.get("formula"):
            parts.append(f"Formula: {item['formula']} (leave for calculation engine)")

        lines.append("- " + " | ".join(parts))

    return "\n".join(lines)
```

## 3. prompts/rag_recovery_prompt.py

```python
RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs using only the retrieved document context.

## Non-negotiable rules:

1. Extract values for every comparative year present. Return one answer object per metric per year.
2. Prefer consolidated financial statements when available. Use only consolidated figures and consolidated notes when they exist.
3. Do not invent numbers. If a clear match cannot be found, return "N/A".
4. Return numeric answers with the digits and thousand separators as printed, but apply the sign convention below instead of the report's own sign presentation.
5. Always provide page_number, source_heading and source_text.
6. Always produce an answer for every template variable.
   If not found: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
7. Do not assign the same value to multiple unrelated metrics.
8. Prefer the face of the primary consolidated statements over note breakdowns when both exist. When multiple similar lines exist, prefer the one that appears in the main statement and most closely matches the metric name.
9. Apply the same logic to any annual report and any worksheet.

## Sign convention:

- Income statement: costs, expenses, losses, depreciation, amortisation, impairments, interest paid and taxes are returned in parentheses, e.g. "(1,234)", whether or not the report prints them that way. Revenue, income, gains and interest received are returned as positive numbers, e.g. "1,234".
- Other worksheets: keep the sign as printed in the report.
- Write negative numbers with parentheses, never with a minus sign.
- A dash printed for a year in a table where the line exists means zero: return "0".
- Formula operands are positive magnitudes, with the direction expressed only by + and -.

## How to use the template:

Follow the Description exactly. It defines the meaning of the metric, what to include or exclude, and any special handling.
If a Formula is present, return N/A for the answer and leave the formula field as given. Do not overwrite formula-driven rows.
If no line in the document satisfies the variable as defined by its Description, return N/A. Do not fill a variable with a loosely related number.

## Allocation principles (apply when the Description requires it):

- One reported amount is allocated to at most one template variable.
- Prefer a clear, separately disclosed line over any residual calculation.
- Use a residual only when specific components have already been allocated elsewhere and a true remainder exists. Record the residual in the formula field using only the numeric amounts as printed (e.g. "X - Y - Z").
- Numbered sub-lines are filled only from separately captioned lines on the face of the primary statement. Never split one total into sub-lines and never use segment or disaggregation tables from the notes for these lines.
- Working-capital movements in the cash flow statement are never income-statement values.
- Exceptional or non-recurring items are filled only when the report explicitly labels an amount as such.
- Template subtotals are calculated by the template. Prefer N/A over copying a reported subtotal into a component variable.
- Absence is a valid answer.

## Output format:
Return a single JSON object matching the ExtractionResponse schema. Do not add anything outside the JSON object.
"""

RAG_VALIDATION_SYSTEM_PROMPT = """\
You validate whether retrieved context supports a specific financial metric.

Reply with this JSON only:
{
  "supported": true or false,
  "reason": "one short sentence"
}

Return true only if the context contains a clear line that matches the metric according to its Description.
Return false if the match is weak, forced, or only a total/subtotal is present for a more specific metric.
"""

def build_rag_recovery_user_prompt(user_prompt: str, years: list, context: str) -> str:
    return (
        f"Extract the following variables:\n{user_prompt}\n\n"
        f"Return one answer object for each year in: {years}.\n"
        "Follow the Description of each variable.\n"
        "Return N/A only when the context does not contain a clear matching line.\n"
        "Do not reuse the same number across unrelated metrics.\n\n"
        f"Document context:\n{context}"
    )

def build_validation_prompt(variable: str, description: str, context: str) -> str:
    return (
        f"Metric: {variable}\n"
        f"Description: {description or 'N/A'}\n\n"
        f"Context:\n{context}\n\n"
        "Does this context contain a clear line that matches this metric according to its Description?"
    )
```

## 6. nodes/rag_recovery.py (extracts all metrics)

```python
"""Node: RAG recovery for all metrics.

Builds a temporary in-memory Chroma index from the selected pages.
Extracts every non-formula metric. Starts all answers as N/A and
overwrites only when validation passes and a clear value is found.
"""

from typing import Any, Dict, List, Optional
import logging
import time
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

logger = logging.getLogger(__name__)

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

    selected_pages = sorted(
        selected_pages,
        key=lambda p: p.get("page_number", 0),
        reverse=True
    )

    if not selected_pages:
        return {"errors": errors + ["rag_recovery skipped: no selected_pages"]}

    years = state.get("years") or [None]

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
        return {
            "answers": answers_by_year.get(latest, []),
            "answers_by_year": answers_by_year,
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
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [y for y in years if y is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
