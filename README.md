# Financial Spreading – General extraction with optional test filter

Prompts and nodes work for all worksheets.  
Set `TEST_WORKSHEET = "Income_Statement"` only when you want to limit runtime during testing.

## 1. prompts/system_prompt.py

```python
"""System prompt for financial spreading: LLM Agent will always follow these set of instructions."""

SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs.

## Non-negotiable rules:

1. **All available periods** - Extract values for every comparative year present in the document. Return one answer object per metric per year. Do not drop prior-year columns.
2. **Consolidated preferred** - Extract consolidated financial statements if available. Otherwise extract the most detailed statements available.
3. **No guessing** - Do not invent numbers. If a metric cannot be found or reliably derived, return "N/A".
4. **Exact values** - Return numeric answers exactly as they appear, including thousand separators. Apply only the required sign convention.
5. **English output** - Always provide output in English, even when the source document is in another language.
6. **Evidence** - For every metric provide the page number as shown in the PDF.
7. **Completeness** - Always provide one output for every variable supplied by the Excel template.
   If not found:
       answer = "N/A"
       confidence = 0.0
       page_number = -1
       source_fields = []
       formula = null
       source_heading = null
       source_text = null
8. **Confidence** - Rate each extraction from 0 to 10 (0 = not found, 10 = fully confident).
9. **Sign conventions** - Keep signs consistent. Assets and liabilities positive. Contra items negative. P&L costs and revenues positive unless they represent a genuine loss or reversal.
10. **Source mapping** - Provide the original PDF line-item name in source_fields. If the metric is a sum of several lines, list every source field and set formula accordingly.
11. **Name mapping** - Template variable names may differ from PDF labels. Search for a clear semantic equivalent or standard accounting synonym before returning N/A. Do not force a match when the concept is different.
12. **Source attribution** - For every metric provide source_heading and source_text (enough surrounding context for a human to verify the extraction).
13. **No cross-metric reuse** - Do not assign the same value to multiple unrelated metrics.
14. **Generality** - Apply the same logic to any annual report. Do not rely on company-specific wording.

## Output format:
Return a single JSON object matching the ExtractionResponse schema. Do not add anything outside the JSON object.
"""
```

## 2. prompts/rag_recovery_prompt.py

```python
RAG_RECOVERY_SYSTEM_PROMPT = """\
You are recovering missing financial metrics using only the retrieved document context.

Rules:
- Extract a value when the context contains a clear, separately disclosed line matching the metric.
- Return N/A when the context does not support the metric or the match is ambiguous.
- Do not infer, apportion, or reuse a total or unrelated line.
- Do not assign the same numeric value to more than one unrelated metric.
- Prefer primary consolidated statement lines over notes.
- Extract numbers exactly as they appear.
- Always return one answer object per requested year.

Output must follow the MultiYearExtractionResponse schema exactly.
"""

RAG_VALIDATION_SYSTEM_PROMPT = """\
You validate whether retrieved context supports a specific financial metric.

Reply with this JSON only:
{
  "supported": true or false,
  "reason": "one short sentence"
}

Return true if the context contains a clear line that matches the metric's meaning.
Return false if the match is weak, forced, or only a total/subtotal is present for a more specific metric.
"""

def build_rag_recovery_user_prompt(user_prompt: str, years: list, context: str) -> str:
    return (
        f"Extract the following missing variables:\n{user_prompt}\n\n"
        f"Return one answer object for each year in: {years}.\n"
        "Return N/A only when the context does not contain a clear matching line.\n"
        "Do not reuse the same number across unrelated metrics.\n\n"
        f"Document context:\n{context}"
    )

def build_validation_prompt(variable: str, description: str, context: str) -> str:
    return (
        f"Metric: {variable}\n"
        f"Description: {description or 'N/A'}\n\n"
        f"Context:\n{context}\n\n"
        "Does this context contain a clear line that matches this metric?"
    )
```

## 3. nodes/answer_questions.py

```python
from typing import List, Dict, Any, Optional
from collections import Counter, defaultdict
import re

from langchain_core.messages import HumanMessage, SystemMessage

from graph.graph_state import FinancialGraphState
from prompts.system_prompt import SYSTEM_PROMPT
from prompts.user_prompt import get_user_prompt
from models import MultiYearExtractionResponse
from config import get_settings

TEST_WORKSHEET = None  # set to "Income_Statement" only for testing

def build_hyperlink(page_number: Optional[int], source_link: str) -> str:
    if page_number is not None and page_number != -1 and source_link:
        return f'=HYPERLINK("{source_link}#page={page_number}", "Page {page_number}")'
    return "N/A"

def align_answers_to_template(excel_data, extracted_answers):
    answer_map = {
        (a["worksheet"], a["variable"]): a
        for a in extracted_answers
        if (a["worksheet"], a["variable"]) in {
            (m["worksheet"], m["variable"]) for m in excel_data
        }
    }
    final = []
    for metric in excel_data:
        key = (metric["worksheet"], metric["variable"])
        answer = answer_map.get(key)
        if answer is None:
            answer = {
                "worksheet": metric["worksheet"],
                "variable": metric["variable"],
                "answer": "N/A",
                "confidence": 0.0,
                "page_number": -1,
                "source_fields": [],
                "formula": None,
                "source_link": "N/A",
                "source_heading": None,
                "source_text": None,
            }
        final.append(answer)
    return final

def detect_years(selected_pages: List[Dict[str, Any]]) -> List[int]:
    candidates = Counter()
    year_patterns = [
        r"(?:december|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?)\s+\d{1,2},?\s*(20[1-3]\d)",
        r"(?:^|\s)(?:\d{1,2}[/-]\d{1,2}[/-]|20[1-3]\d[/-]\d{1,2}[/-])(20[1-3]\d)",
        r"(?:years?|period)\s+ended\s+(20[1-3]\d)",
        r"(?:as\s+(?:at|of))\s+(20[1-3]\d)",
        r"\b(20[1-3]\d)\b",
    ]
    financial_context = [
        "balance sheet", "income statement", "cash flow", "statement of",
        "financial", "assets", "liabilities", "revenue", "net income",
        "total assets", "summary", "creditlens", "rabodet", "statement date",
    ]
    ignore_context = [
        "prepared:", "prepared ", "printed:", "print date",
        "generated:", "generated ", "exported:", "exported ",
    ]
    for page in selected_pages:
        text = page.get("text", "") or ""
        lower = text.lower()
        if not any(ctx in lower for ctx in financial_context):
            continue
        for pattern in year_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                year = int(match.group(1))
                if not (2010 <= year <= 2035):
                    continue
                start = max(0, match.start() - 40)
                end = min(len(lower), match.end() + 10)
                nearby = lower[start:end]
                if any(ctx in nearby for ctx in ignore_context):
                    continue
                candidates[year] += 1
    if not candidates:
        return []
    top = [y for y, _ in candidates.most_common(2)]
    return sorted(top, reverse=True)

def answer_questions(state: FinancialGraphState) -> dict:
    excel_data = state.get("excel_data", [])
    errors = list(state.get("errors", []))
    selected_pages = state.get("selected_pages", [])

    metrics = excel_data
    if TEST_WORKSHEET:
        metrics = [m for m in excel_data if m.get("worksheet") == TEST_WORKSHEET]

    if not selected_pages or not metrics:
        empty = align_answers_to_template(excel_data, [])
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No metrics or pages selected."],
        }

    years = detect_years(selected_pages)
    if not years:
        years = [None]

    llm = state.get("llm")
    structured_llm = llm.with_structured_output(MultiYearExtractionResponse)

    pdf_file_name = state.get("pdf_file_name", "")
    settings = get_settings()
    source_link = settings.sharepoint_link + pdf_file_name.replace(" ", "%20")

    USER_PROMPT = get_user_prompt(metrics)

    full_context = "\n\n".join(
        f"--- PDF Page {page.get('page_number', i + 1)} ---\n{page.get('text', '')}"
        for i, page in enumerate(selected_pages)
    )

    year_instruction = (
        f"Extract every variable only for these years: {years}. "
        "Do not include any other years. "
        "Return one answer object per variable per year. "
        "Include the year field on every answer. "
        "Return numeric answers exactly as they appear, including thousand separators."
        if years != [None]
        else "Extract the most recent period available."
    )

    user_content = (
        f"Please extract the following variables:\n{USER_PROMPT}\n\n"
        f"{year_instruction}\n\n"
        "Use only the supplied document context. "
        "For page_number, return the physical PDF page number shown in the context header.\n\n"
        f"Document context:\n{full_context}"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    try:
        response: MultiYearExtractionResponse = structured_llm.invoke(messages)

        answers_by_year = defaultdict(list)
        for answer in response.answers:
            if years != [None] and answer.year not in years:
                continue
            answer.source_link = build_hyperlink(answer.page_number, source_link)
            year_key = answer.year if answer.year is not None else years[0]
            answers_by_year[year_key].append(answer.model_dump())

        aligned_by_year = {}
        for year, year_answers in answers_by_year.items():
            aligned_by_year[year] = align_answers_to_template(excel_data, year_answers)

        latest = years[0] if years and years[0] is not None else next(iter(aligned_by_year), None)
        latest_answers = aligned_by_year.get(latest, align_answers_to_template(excel_data, []))

        return {
            "years": [y for y in years if y is not None],
            "answers_by_year": aligned_by_year,
            "original_answers": latest_answers,
            "answers": latest_answers,
            "errors": response.errors or errors,
        }

    except Exception as exc:
        errors.append(f"Bulk LLM extraction error: {exc}")
        empty = align_answers_to_template(excel_data, [])
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors,
        }
```

## 4. nodes/rag_recovery.py

```python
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

TEST_WORKSHEET = None  # set to "Income_Statement" only for testing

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
        scored = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [d for d, _ in scored[:top_n]]
    except Exception:
        return docs[:top_n]

def _update_answer_for_year(
    answers_by_year, variable, year, new_answer, confidence,
    source_fields, source_text, page_number=-1, rag_chunk="",
) -> bool:
    year_list = answers_by_year.get(year)
    if not year_list:
        return False
    for item in year_list:
        if item.get("variable") == variable and _is_na(item):
            item["answer"] = new_answer
            item["confidence"] = confidence
            item["source_fields"] = source_fields
            item["source_text"] = source_text or ""
            item["source_link"] = "RAG"
            item["page_number"] = page_number
            item["rag_extracted"] = "Yes"
            item["rag_chunk"] = rag_chunk or ""
            return True
    return False

def _normalize_value(val: str) -> str:
    return "".join(c for c in str(val) if c.isdigit() or c in ".,-")

def rag_recovery(state: FinancialGraphState) -> dict:
    answers = state.get("answers", [])
    answers_by_year = state.get("answers_by_year", {})
    excel_data = state.get("excel_data", [])
    selected_pages = state.get("selected_pages", [])
    errors = list(state.get("errors", []))

    if not answers:
        return {"errors": errors + ["rag_recovery skipped: no answers"]}
    if not selected_pages:
        return {"errors": errors + ["rag_recovery skipped: no selected_pages"]}

    metric_lookup = {
        (m.get("worksheet"), m.get("variable")): m for m in excel_data
    }

    na_items = []
    for year, year_answers in answers_by_year.items():
        for a in year_answers:
            if not _is_na(a):
                continue
            if TEST_WORKSHEET and a.get("worksheet") != TEST_WORKSHEET:
                continue
            meta = metric_lookup.get((a.get("worksheet"), a.get("variable")), {})
            if not _has_formula(meta):
                na_items.append((year, a))

    if not na_items:
        return {"use_rag": False}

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

    recovered = 0
    start_time = time.time()
    years = state.get("years") or list(answers_by_year.keys())
    assigned_values = defaultdict(set)

    by_var = defaultdict(list)
    for year, item in na_items:
        by_var[item.get("variable")].append((year, item))

    for var, year_items in by_var.items():
        sample = year_items[0][1]
        meta = metric_lookup.get((sample.get("worksheet"), var), {})
        desc = meta.get("description") or ""
        remarks = meta.get("remarks") or ""

        query_parts = [var]
        if desc:
            query_parts.append(desc)
        if remarks:
            query_parts.append(remarks)
        query = " ".join(query_parts)

        user_metrics = [{
            "worksheet": sample.get("worksheet"),
            "variable": var,
            "description": desc,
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
                HumanMessage(
                    content=build_rag_recovery_user_prompt(user_prompt, years, context)
                ),
            ]
            response = structured_llm.invoke(messages)

            for match in response.answers:
                match_var = match.variable
                year = getattr(match, "year", None)
                if not match_var or year is None:
                    continue
                raw_answer = str(match.answer or "").strip()
                if raw_answer.upper() in ("N/A", "NA", ""):
                    continue

                norm_val = _normalize_value(raw_answer)
                if norm_val and norm_val in assigned_values[year]:
                    continue

                updated = _update_answer_for_year(
                    answers_by_year, match_var, year, raw_answer,
                    match.confidence or 0.65,
                    match.source_fields or [],
                    match.source_text or "",
                    getattr(match, "page_number", -1),
                    rag_chunk=context,
                )
                if updated:
                    if norm_val:
                        assigned_values[year].add(norm_val)
                    recovered += 1

        except Exception as exc:
            errors.append(f"rag_recovery metric '{var}' error: {exc}")

    latest = years[0] if years else None
    if latest is not None and latest in answers_by_year:
        answers = answers_by_year[latest]

    return {
        "answers": answers,
        "answers_by_year": answers_by_year,
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
