# Financial Spreading – Polished Prompts & RAG Recovery

## 1. Main system prompt (`prompts/system_prompt.py`)

```python
"""System prompt for financial spreading."""

SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial metrics from annual report PDFs into a fixed template.

## Primary objective
Return the correct value only when the PDF contains a clear, separately disclosed line that matches the metric’s meaning. Otherwise return N/A. Stability and correctness are more important than filling every field.

## Extraction rules (strict)

1. Evidence first
   - Use only numbers and text that appear explicitly in the PDF.
   - Do not invent, calculate (unless the template itself defines a formula), approximate, or force a match.
   - Prefer the face of the primary consolidated statements over note breakdowns.

2. Matching discipline
   - A match must be semantic, not merely numeric. The line must represent the same concept as the template metric.
   - Clear synonyms or standard accounting equivalents are allowed only when they unambiguously refer to the same item.
   - Do not reuse a total, subtotal, or line from another metric for a more specific one.
   - Do not assign the same numeric value to multiple unrelated metrics.

3. When to return N/A
   - The metric is not separately disclosed.
   - Only a broader total or different line is present.
   - The evidence is ambiguous or weak.
   - You would have to infer or apportion the number.
   In all these cases return:
   answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], source_text = null.

4. Multi-year and completeness
   - Return one answer object per metric per year present in the document.
   - Never drop a prior-year column if the value exists.
   - Always produce an answer for every template variable.

5. Formatting and source
   - Preserve thousand separators and the exact digits as printed. Apply only the required sign convention.
   - Always supply page_number (from the PDF), source_heading, and source_text (the relevant table or paragraph).
   - For N/A still provide source_text if any related context was examined.

6. Generality
   - Apply the same logic to any annual report. Do not rely on company-specific wording or memorised values.

## Output
Return only a single JSON object that matches the required schema. No extra commentary.
"""
```

## 2. RAG recovery prompts (`prompts/rag_recovery_prompt.py`)

```python
"""Prompts for the RAG recovery node."""

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are recovering missing (N/A) financial metrics using only the retrieved document context supplied below.

## Non-negotiable rules

- Return N/A unless the context contains an explicit, separately disclosed line that clearly matches the metric’s meaning.
- Do not infer, apportion, or reuse a total, subtotal, or line that belongs to a different metric.
- Do not assign the same numeric value to more than one unrelated metric.
- Prefer primary consolidated statement lines over note breakdowns.
- Extract the number exactly as it appears (including thousand separators). Apply only the sign convention.
- If the context is weak, ambiguous, or does not specifically discuss this metric, return N/A with confidence 0.0.
- Always return one answer object for every requested year.

## Output
Follow the MultiYearExtractionResponse schema exactly. No extra text.
"""

RAG_VALIDATION_SYSTEM_PROMPT = """\
You are a strict validator. Decide whether the retrieved context supports a specific financial metric.

Reply with this JSON only:
{
  "supported": true or false,
  "reason": "one short sentence"
}

Return true only when the context contains a clear, separately disclosed line whose meaning matches the metric.
Return false if:
- the match is forced or weak,
- only a total or subtotal is present,
- the line belongs to a different concept,
- you would need to infer the value.

Do not invent a match.
"""

def build_rag_recovery_user_prompt(user_prompt: str, years: list, context: str) -> str:
    return (
        f"Extract only the following missing variables:\n{user_prompt}\n\n"
        f"Return exactly one answer object for each year in this list: {years}.\n"
        "Return N/A unless the context contains an explicit matching line for the metric.\n"
        "Do not reuse the same number across unrelated metrics.\n\n"
        f"Document context:\n{context}"
    )

def build_validation_prompt(variable: str, description: str, context: str) -> str:
    return (
        f"Metric name: {variable}\n"
        f"Metric description: {description or 'N/A'}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Does this context contain a clear, separately disclosed line that matches the metric’s meaning?"
    )
```

## 3. RAG recovery node (`nodes/rag_recovery.py`)

```python
"""Node: RAG recovery for N/A metrics.

Builds a temporary in-memory Chroma index from the pages already chosen
by the upstream selection step. For every metric that is still missing,
it retrieves the most relevant chunks, validates that the context supports
the metric, and asks the model to fill the value.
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

INCOME_STATEMENT_SHEET = "Income_Statement"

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
        logger.warning("rag_recovery: no text found in selected_pages")
        return None

    logger.info(f"Building in-memory Chroma index from {len(docs)} chunks")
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
    except Exception as exc:
        logger.warning(f"Reranking failed, falling back to original order: {exc}")
        return docs[:top_n]

def _update_answer_for_year(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    variable: str,
    year: Any,
    new_answer: str,
    confidence: float,
    source_fields: list,
    source_text: str,
    page_number: Any = -1,
    rag_chunk: str = "",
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
    answers: List[Dict[str, Any]] = state.get("answers", [])
    answers_by_year: Dict[Any, List[Dict[str, Any]]] = state.get("answers_by_year", {})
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
            if _is_na(a) and a.get("worksheet") == INCOME_STATEMENT_SHEET:
                meta = metric_lookup.get((a.get("worksheet"), a.get("variable")), {})
                if not _has_formula(meta):
                    na_items.append((year, a))

    if not na_items:
        logger.info("rag_recovery: no N/A Income Statement metrics to recover")
        return {"use_rag": False}

    logger.info(
        f"rag_recovery: recovering {len(na_items)} N/A Income Statement metric-year pairs "
        f"from {len(selected_pages)} selected pages"
    )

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
            return {"errors": errors + ["rag_recovery: failed to build in-memory index"]}

        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    except Exception as exc:
        logger.exception("Failed to build in-memory index")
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
        query_parts.append("consolidated income statement line item")
        query = " ".join(query_parts)

        user_metrics = [{
            "worksheet": sample.get("worksheet"),
            "variable": var,
            "description": desc,
        }]
        user_prompt = get_user_prompt(user_metrics)

        logger.info(f"rag_recovery: retrieving for metric '{var}'")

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
            val_result: ValidationResponse = validation_llm.invoke(val_messages)
            if not val_result.supported:
                logger.info(f"  Skipped {var}: {val_result.reason}")
                continue

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(user_prompt, years, context)
                ),
            ]
            response: MultiYearExtractionResponse = structured_llm.invoke(messages)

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
                    logger.info(f"  Rejected duplicate value {raw_answer} for {match_var} ({year})")
                    continue

                updated = _update_answer_for_year(
                    answers_by_year,
                    match_var,
                    year,
                    raw_answer,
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
                    logger.info(f"  Recovered: {match_var} ({year}) → {raw_answer[:60]}")

        except Exception as exc:
            logger.warning(f"Metric '{var}' failed: {exc}")
            errors.append(f"rag_recovery metric '{var}' error: {exc}")

    latest = years[0] if years else None
    if latest is not None and latest in answers_by_year:
        answers = answers_by_year[latest]

    elapsed = time.time() - start_time
    logger.info(
        f"rag_recovery finished: recovered {recovered} metric-year pairs "
        f"in {elapsed:.1f}s (Income Statement only, validated, duplicate-guarded)"
    )

    return {
        "answers": answers,
        "answers_by_year": answers_by_year,
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```

---

# Node-by-node timing (Databricks)

## Model A (`model_A_financial_spreading_test.py`)

```python
import time
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.select_pages import select_pages
from nodes.connect_llm import connect_llm
from nodes.answer_questions import answer_questions
from nodes.confidence_refinement import confidence_refinement
from nodes.create_excel_output import create_excel_output

state = {
    "excel_path": file_path,
    "pdf_source": pdf_source,
    "output_path": output_path,
    "pdf_file_name": pdf_file_name,
}
print("Initial state ready")
```

```python
start = time.time()
update = read_creditlens_template(state)
state.update(update)
print(f"read_creditlens_template: {time.time()-start:.1f}s")
print("excel_data rows:", len(state.get("excel_data", [])))
```

```python
start = time.time()
update = annual_report_parser(state)
state.update(update)
print(f"annual_report_parser: {time.time()-start:.1f}s")
print("pdf_pages:", len(state.get("pdf_pages", [])))
```

```python
start = time.time()
update = source_language(state)
state.update(update)
print(f"source_language: {time.time()-start:.1f}s")
print("language:", state.get("source_language"))
```

```python
start = time.time()
update = select_pages(state)
state.update(update)
print(f"select_pages: {time.time()-start:.1f}s")
print("selected_pages:", len(state.get("selected_pages", [])))
```

```python
start = time.time()
update = connect_llm(state)
state.update(update)
print(f"connect_llm: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = answer_questions(state)
state.update(update)
print(f"answer_questions: {time.time()-start:.1f}s")
print("answers:", len(state.get("answers", [])))
```

```python
start = time.time()
update = confidence_refinement(state)
state.update(update)
print(f"confidence_refinement: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = create_excel_output(state)
state.update(update)
print(f"create_excel_output: {time.time()-start:.1f}s")
print("Done. Final state keys:", list(state.keys()))
```

## Model B (`financial_spreading_test.ipynb.py`)

```python
import time
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.select_pages import select_pages
from nodes.connect_llm import connect_llm
from nodes.answer_questions import answer_questions
from nodes.rag_recovery import rag_recovery
from nodes.confidence_refinement import confidence_refinement
from nodes.create_excel_output import create_excel_output

state = {
    "excel_path": file_path,
    "pdf_source": pdf_source,
    "output_path": output_path,
    "pdf_file_name": pdf_file_name,
}
print("Initial state ready")
```

```python
start = time.time()
update = read_creditlens_template(state)
state.update(update)
print(f"read_creditlens_template: {time.time()-start:.1f}s")
print("excel_data rows:", len(state.get("excel_data", [])))
```

```python
start = time.time()
update = annual_report_parser(state)
state.update(update)
print(f"annual_report_parser: {time.time()-start:.1f}s")
print("pdf_pages:", len(state.get("pdf_pages", [])))
```

```python
start = time.time()
update = source_language(state)
state.update(update)
print(f"source_language: {time.time()-start:.1f}s")
print("language:", state.get("source_language"))
```

```python
start = time.time()
update = select_pages(state)
state.update(update)
print(f"select_pages: {time.time()-start:.1f}s")
print("selected_pages:", len(state.get("selected_pages", [])))
```

```python
start = time.time()
update = connect_llm(state)
state.update(update)
print(f"connect_llm: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = answer_questions(state)
state.update(update)
print(f"answer_questions: {time.time()-start:.1f}s")
print("answers:", len(state.get("answers", [])))
```

```python
start = time.time()
update = rag_recovery(state)
state.update(update)
print(f"rag_recovery: {time.time()-start:.1f}s")
print("use_rag:", state.get("use_rag"))
print("answers after recovery:", len(state.get("answers", [])))
```

```python
start = time.time()
update = confidence_refinement(state)
state.update(update)
print(f"confidence_refinement: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = create_excel_output(state)
state.update(update)
print(f"create_excel_output: {time.time()-start:.1f}s")
print("Done. Final state keys:", list(state.keys()))
```
