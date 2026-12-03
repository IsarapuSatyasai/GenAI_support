```python
"""Node: RAG recovery — extraction only, hybrid table-aware rerank.

Builds an in-memory Chroma index from selected pages, retrieves candidates,
reranks with semantic + table + label + section signals, then extracts with
the RAG system prompt. Confidence review stays in confidence_refinement.
"""

from typing import Any, Dict, List, Optional, Tuple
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

TEST_SHEET = None  # e.g. "Income_Statement"

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])"
    r"(?:\(|)?"
    r"\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?"
    r"(?:\)|)?"
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2}"
    r")",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?|€\s*['']?000|\$\s*['']?000)\b",
    re.IGNORECASE,
)


def _normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))).strip().casefold()


def _primary_statement_docs(pages: List[Dict[str, Any]]) -> List[Document]:
    title = re.compile(
        r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
        r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
        r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|balance\s+sheets?)\b",
        re.IGNORECASE,
    )
    docs, seen = [], set()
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
        docs.append(
            Document(
                page_content=text,
                metadata={"page_number": page_no, "is_primary": True},
            )
        )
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
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    for page in selected_pages:
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
        if not text.strip():
            continue
        page_no = page.get("page_number") or page.get("page") or -1
        categories = page.get("categories") or []
        meta = {
            "page_number": page_no,
            "categories": ",".join(categories)
            if isinstance(categories, list)
            else str(categories),
        }
        if len(text) <= page_char_limit:
            docs.append(Document(page_content=text, metadata=meta))
        else:
            docs.extend(splitter.create_documents([text], metadatas=[meta]))
    if not docs:
        return None
    return Chroma.from_documents(
        docs, embedding_model, collection_name=f"rag_recovery_{uuid4().hex}"
    )


def _label_terms(variable: str, description: str = "") -> List[str]:
    terms = []
    t = _normalize_text(variable)
    if t and t not in {"other", "type", "currency", "name"}:
        terms.append(t)
    desc = _normalize_text(description)
    if desc:
        for token in re.findall(r"[a-z][a-z\-/]{3,}", desc):
            if token in {
                "goodwill", "inventory", "inventories", "receivable", "receivables",
                "payable", "payables", "depreciation", "amortisation", "amortization",
                "impairment", "revenue", "turnover", "equity", "cash", "lease",
                "provision", "deferred", "subsidiary", "subsidiaries", "intangible",
                "tangible", "liability", "liabilities", "dividend", "interest",
            }:
                terms.append(token)
    seen, out = set(), []
    for x in terms:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _table_structure_score(text: str) -> float:
    if not text:
        return 0.0
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    numeric_lines = sum(1 for ln in lines if _NUMBER_RE.search(ln))
    multi_number_lines = sum(1 for ln in lines if len(_NUMBER_RE.findall(ln)) >= 2)
    year_hits = len(_YEAR_RE.findall(text))
    unit_hits = 1.0 if _UNIT_RE.search(text) else 0.0
    header_hits = 1.0 if _TABLE_HINT_RE.search(text) else 0.0
    density = numeric_lines / max(len(lines), 1)
    multi = multi_number_lines / max(len(lines), 1)
    score = (
        0.35 * min(density / 0.25, 1.0)
        + 0.25 * min(multi / 0.15, 1.0)
        + 0.20 * min(year_hits / 3.0, 1.0)
        + 0.10 * unit_hits
        + 0.10 * header_hits
    )
    return float(min(score, 1.0))


def _label_match_score(text: str, labels: List[str]) -> float:
    if not labels:
        return 0.0
    norm = _normalize_text(text)
    hits = sum(1 for lab in labels if lab and lab in norm)
    return min(hits / max(len(labels), 1), 1.0)


def _section_boost(doc: Document, worksheet: str) -> float:
    cats = _normalize_text(str((doc.metadata or {}).get("categories") or ""))
    ws = _normalize_text(worksheet or "")
    if doc.metadata.get("is_primary"):
        return 0.15
    if "income" in ws and ("income_statement" in cats or "notes_income" in cats):
        return 0.12
    if any(k in ws for k in ("asset", "current_assets", "fixed")) and (
        "balance_sheet" in cats or "notes_balance" in cats
    ):
        return 0.12
    if any(k in ws for k in ("liab", "provision", "worth", "equity")) and (
        "balance_sheet" in cats or "notes_balance" in cats or "changes_in_equity" in cats
    ):
        return 0.12
    if "off_balance" in ws and ("notes" in cats or "other_financial" in cats):
        return 0.10
    if "report_metadata" in ws and ("company_metadata" in cats or "auditor" in cats):
        return 0.10
    return 0.0


def _cross_encoder_scores(docs: List[Document], query: str, model_name: str) -> List[float]:
    if not docs:
        return []
    try:
        model = _reranker(model_name)
        pairs = [(query, d.page_content) for d in docs]
        scores = model.predict(pairs)
        return [float(s) for s in scores]
    except Exception:
        logger.exception("cross-encoder rerank failed; falling back to zeros")
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def rerank_financial_chunks(
    docs: List[Document],
    query: str,
    *,
    variable: str,
    description: str,
    worksheet: str,
    model_name: str,
    top_n: int,
    w_semantic: float = 0.45,
    w_table: float = 0.25,
    w_label: float = 0.20,
    w_section: float = 0.10,
) -> List[Document]:
    if not docs:
        return []

    labels = _label_terms(variable, description)
    semantic = _minmax(_cross_encoder_scores(docs, query, model_name))

    scored: List[Tuple[float, int, Document]] = []
    for i, doc in enumerate(docs):
        text = doc.page_content or ""
        final = (
            w_semantic * semantic[i]
            + w_table * _table_structure_score(text)
            + w_label * _label_match_score(text, labels)
            + w_section * _section_boost(doc, worksheet)
        )
        page_no = int((doc.metadata or {}).get("page_number") or 0)
        scored.append((final, page_no, doc))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [doc for _, __, doc in scored[:top_n]]


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
) -> None:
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
    retrieve_mult = max(int(getattr(settings, "rag_retrieve_multiplier", 1)), 1)
    retrieve_k = top_k * retrieve_mult

    w_semantic = float(getattr(settings, "rag_rerank_w_semantic", 0.45))
    w_table = float(getattr(settings, "rag_rerank_w_table", 0.25))
    w_label = float(getattr(settings, "rag_rerank_w_label", 0.20))
    w_section = float(getattr(settings, "rag_rerank_w_section", 0.10))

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
            return {
                "errors": errors + ["rag_recovery: failed to build index"],
                "use_rag": False,
            }
        retriever = vectorstore.as_retriever(search_kwargs={"k": retrieve_k})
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
        worksheet = metric.get("worksheet") or ""
        query = " ".join(p for p in [var, worksheet.replace("_", " ")] if p).strip()

        user_metrics = [{
            "worksheet": worksheet,
            "variable": var,
            "description": desc,
            "formula": metric.get("formula"),
        }]
        user_prompt = get_user_prompt(user_metrics)

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = rerank_financial_chunks(
                    docs,
                    query,
                    variable=var or "",
                    description=desc,
                    worksheet=worksheet,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                    w_semantic=w_semantic,
                    w_table=w_table,
                    w_label=w_label,
                    w_section=w_section,
                )
            else:
                docs = docs[:rerank_top_n]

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
"""RAG recovery prompts — description-driven, synonym-aware, table-focused."""

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs
for a CreditLens / RaboDet-style template.

Use ONLY the supplied document context. Do not invent, extrapolate, or use external knowledge.

## How to use each template metric (do this first)

For every variable you receive three fields:
- Variable name (short label in the template)
- Description (the authoritative definition of what to extract)
- Formula (if any)

Rules:
1. The Description is the source of truth. Read it fully before extracting.
2. Extract only what the Description allows to be included; exclude what it says to exclude.
3. If Formula is present and non-empty → answer MUST be "N/A". Do not compute or overwrite formula-driven rows. Keep the formula as given.
4. If the Description and the report line wording differ, follow the Description’s meaning, not a superficial name match.
5. If no line in the context clearly satisfies the Description → "N/A". Absence is a valid answer.

## Synonyms and equivalent line labels

Annual reports rarely use the exact CreditLens variable name. You must map report wording to the Description.

- Treat common financial synonyms as the same concept when the Description matches
  (examples: revenue / net sales / turnover; profit or loss / income statement;
  financial position / balance sheet; inventories / stock; receivables / debtors;
  payables / creditors; PPE / property, plant and equipment; D&A / depreciation and amortisation).
- Do not map on synonym alone. The report line must still satisfy the Description
  (scope, consolidated vs parent, gross vs net, current vs non-current, cash vs non-cash, etc.).
- Prefer the line whose meaning matches the Description, even if another line’s title is closer to the Variable name.
- Never use a synonym match to justify taking a total, subtotal, or neighboring row when the Description asks for a specific component.

## Core extraction rules

1. Return one answer object per requested metric per comparative year present in the context.
2. Prefer consolidated statements and consolidated notes. Ignore parent/standalone figures when consolidated figures exist.
3. Prefer the face of the primary statements (income statement, balance sheet, cash flow, changes in equity) over note breakdowns when both satisfy the Description.
4. When several similar lines exist, choose the one that best matches the Description (then the Variable name), on the main statement when possible.
5. Always return an answer for every requested variable:
   - Found: answer, confidence, page_number, source_fields, formula (only if residual), source_heading, source_text.
   - Not found or unclear: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
6. Never assign the same reported amount to unrelated metrics.
7. Never force a match. Weak, partial, or only thematic similarity → "N/A".

## Reading financial tables

Most CreditLens values sit in tables:
- Read column headers (years, current/prior, units such as thousands or millions).
- Bind each number to the correct year column. Do not mix years.
- Use the full row label; do not take a nearby total when the specific line is missing.
- Prefer a complete row (label + values) over a fragment with numbers but no clear label.
- Keep scale and currency as printed; do not rescale.
- If a table continues across chunks/pages, only use rows that clearly belong to the same line item.

## Sign convention

- Income statement: costs, expenses, losses, depreciation, amortisation, impairments, interest paid, and taxes → parentheses, e.g. "(1,234)", whether or not the report uses a minus sign. Revenue, income, gains, and interest received → positive, e.g. "1,234".
- Other worksheets: keep the sign as printed.
- Never use a minus sign in the answer; use parentheses for negatives.
- A dash on an existing line means zero → "0".
- Formula operands are positive magnitudes; direction only via + and -.

## Allocation

- One reported amount maps to at most one template variable.
- Prefer a clear, separately captioned line over any residual.
- Use a residual only when components are already allocated and a true remainder exists; put printed amounts only in formula (e.g. "X - Y - Z").
- Numbered sub-lines only from separately captioned lines on the face of the primary statement. Do not split one total into sub-lines. Do not use segment/disaggregation note tables for those lines.
- Cash-flow working-capital movements are never income-statement values.
- Exceptional/non-recurring items only when the report explicitly labels them as such.
- Template subtotals are calculated by the template; prefer "N/A" over copying a reported subtotal into a component variable.

## Output

Return a single JSON object matching the MultiYearExtractionResponse schema.
No text outside the JSON.
For found values always set:
- page_number from the chunk/page header when available, else -1
- source_heading (table or section title if visible)
- source_text (exact row label and figures used, including year headers when present)
- source_fields (report line name(s) actually used)
Set confidence from how directly the report line satisfies the Description (exact clear match high; weak or inferred low, or return N/A).
"""


def build_rag_recovery_user_prompt(
    user_prompt: str, years: list, context: str
) -> str:
    return (
        f"Extract the following variables:\n{user_prompt}\n\n"
        f"Return one answer object for each year in: {years}.\n\n"
        "Before extracting each metric:\n"
        "1) Read its Description carefully and treat it as the definition of what to extract.\n"
        "2) If Formula is present, return N/A for that metric.\n"
        "3) Allow reasonable financial synonyms for line labels only when the Description is still satisfied.\n"
        "4) Values are usually in tables: respect year columns, units, and exact row meaning.\n"
        "5) Return N/A when the context has no clear matching line for that year.\n"
        "6) Do not reuse the same number across unrelated metrics.\n"
        "Use only the document context below.\n\n"
        f"Document context:\n{context}"
    )
```

```python
    # --- Azure OpenAI / LLM ---
    openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-5.4"
    azure_openai_api_version: str = "2024-10-21"
    llm_temperature: float = 0.0
    llm_top_p: float = 1.0
    llm_seed: int = 1234

    # --- RAG core ---
    rag_llm_model: str = "gpt-5.4"
    rag_embedding_model: str = "text-embedding-3-large"
    rag_similarity_top_k: int = 12          # candidate pool before rerank
    rag_rerank_top_n: int = 8               # chunks kept after hybrid rerank
    rag_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-2-v2"
    rag_rerank_enabled: bool = True
    rag_source_key: str = "pdf_source"
    rag_pdf_loader_type: str = "PyMuPDFLoader"
    rag_remove_duplicate_chunks: bool = True
    rag_chunk_size: int = 2000
    rag_chunk_overlap: int = 200
    rag_batch_size: int = 3
    rag_page_char_limit: int = 4000
    rag_sentence_window_size: int = 5

    # --- Hybrid rerank weights (should sum to ~1.0) ---
    rag_rerank_w_semantic: float = 0.45
    rag_rerank_w_table: float = 0.25
    rag_rerank_w_label: float = 0.20
    rag_rerank_w_section: float = 0.10

    # Retrieve a larger pool, then rerank down to rag_rerank_top_n
    # 1 = use rag_similarity_top_k as-is; 2 = retrieve 2x then rerank
    rag_retrieve_multiplier: int = 1
```
