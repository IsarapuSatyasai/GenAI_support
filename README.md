### RAG RECOVERY NODE
```python
from typing import Any, Dict, List, Optional, Tuple, Set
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
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)

logger = logging.getLogger(__name__)

TEST_SHEET = None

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
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
_CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)


def _normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))).strip().casefold()


def _normalize_amount_key(raw: str) -> str:
    s = str(raw or "").strip()
    if not s or s.upper() in {"N/A", "NA", "NONE"}:
        return ""
    neg = (s.startswith("(") and s.endswith(")")) or s.startswith("-")
    digits = re.sub(r"[^\d]", "", s)
    if not digits:
        return ""
    stripped = digits.lstrip("0")
    if not stripped:
        return ""
    return ("-" if neg else "") + stripped


def _signed_number(value: Any) -> Optional[float]:
    text = str(value or "").strip().replace(",", "")
    if not text or text.upper() in {"N/A", "NA", "NONE"}:
        return None
    negative = (text.startswith("(") and text.endswith(")")) or text.startswith("-")
    try:
        number = float(text.strip("()-"))
    except ValueError:
        return None
    return -number if negative else number


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1200]
    if _COMPANY_STATEMENT_RE.search(head):
        if _CONSOLIDATED_HINT_RE.search(head):
            return False
        return True
    return False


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
        if _is_company_statement_text(text):
            continue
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
                metadata={"page_number": page_no, "is_primary": True, "is_company": False},
            )
        )
    return docs


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = metric_meta.get("formula")
    return formula is not None and str(formula).strip() not in ("", "None", "null")


def _is_calculated_subtotal(metric_meta: Dict[str, Any]) -> bool:
    if _has_formula(metric_meta):
        return True
    return (
        metric_meta.get("worksheet") == "Income_Statement"
        and _normalize_name(metric_meta.get("variable")) == "net income before extraordinaries"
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
        if _is_company_statement_text(text):
            continue
        page_no = page.get("page_number") or page.get("page") or -1
        categories = page.get("categories") or []
        meta = {
            "page_number": page_no,
            "is_company": False,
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
                "salaries", "wages", "pension", "share-based", "non-interest",
                "social", "security", "right-of-use", "headcount", "employees",
                "contractor", "subcontracted", "third-party", "bank", "central",
            }:
                terms.append(token)
    seen, out = set(), []
    for x in terms:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _build_retrieval_query(variable: str, worksheet: str, description: str) -> str:
    parts = [variable or "", (worksheet or "").replace("_", " ")]
    desc_clean = re.sub(r"\s+", " ", str(description or "")).strip()
    if desc_clean:
        parts.append(desc_clean[:200])
    return " ".join(p for p in parts if p).strip()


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
    text_head = (doc.page_content or "")[:800]
    if doc.metadata.get("is_primary") or _CONSOLIDATED_HINT_RE.search(text_head):
        base = 0.15
    else:
        base = 0.0
    if _is_company_statement_text(doc.page_content or ""):
        return -0.5
    if "income" in ws and ("income_statement" in cats or "notes_income" in cats):
        return base + 0.12
    if any(k in ws for k in ("asset", "current_assets", "fixed")) and (
        "balance_sheet" in cats or "notes_balance" in cats
    ):
        return base + 0.12
    if any(k in ws for k in ("liab", "provision", "worth", "equity")) and (
        "balance_sheet" in cats or "notes_balance" in cats or "changes_in_equity" in cats
    ):
        return base + 0.12
    return base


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

    docs = [d for d in docs if not _is_company_statement_text(d.page_content or "")]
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


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []
    for year, items in answers_by_year.items():
        entries = [
            f"{it['variable']}={it['answer']}"
            for it in items
            if it.get("worksheet") == worksheet
            and it.get("answer") not in (None, "", "N/A")
        ]
        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))
    return "\n".join(lines)


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    used_amounts: Dict[Any, Set[str]],
    source_link: str,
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

    raw_answer = normalize_answer_sign(str(getattr(match, "answer", "") or "").strip())
    if str(raw_answer).upper() in ("N/A", "NA", "", "NONE"):
        return

    amount_key = _normalize_amount_key(str(raw_answer))
    if amount_key:
        used = used_amounts.setdefault(year, set())
        if amount_key in used:
            return
        used.add(amount_key)

    try:
        confidence = float(getattr(match, "confidence", 0) or 0)
    except (TypeError, ValueError):
        confidence = 0.0

    page_number = getattr(match, "page_number", -1) or -1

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
            item["page_number"] = page_number
            item["formula"] = metric.get("formula")
            item["source_link"] = build_hyperlink(page_number, source_link)
            item["rag_extracted"] = "Yes"
            item["retrieved_chunks"] = [
                {
                    "page_number": d.metadata.get("page_number", -1),
                    "content": d.page_content,
                }
                for d in retrieved_docs
            ]
            break


def _compute_income_statement_subtotals(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    excel_data: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    rows = sorted(
        (m for m in excel_data if m.get("worksheet") == "Income_Statement"),
        key=lambda m: m.get("row_id") or 0,
    )
    if not rows:
        return

    for year, items in answers_by_year.items():
        by_var = {
            _normalize_name(it.get("variable")): it
            for it in items
            if it.get("worksheet") == "Income_Statement"
        }
        running, section, section_count, cumulative = 0.0, 0.0, 0, True
        for m in rows:
            item = by_var.get(_normalize_name(m.get("variable")))
            if not _is_calculated_subtotal(m):
                number = _signed_number(item.get("answer")) if item is not None else None
                if number is not None:
                    section += number
                    section_count += 1
                continue
            value = (running if cumulative else 0.0) + section
            if item is not None and (cumulative or section_count):
                item["answer"] = f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"
                item["formula"] = "calculated subtotal"
                item["confidence"] = 1.0
                errors.append(f"{m['variable'].strip()} ({year}) calculated: {item['answer']}")
            if cumulative:
                running = value
            section, section_count = 0.0, 0
            if _normalize_name(m.get("variable")) == "net income":
                cumulative = False


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])
    selected_pages = list(state.get("selected_pages", []) or [])
    errors = list(state.get("errors", []) or [])

    if TEST_SHEET:
        excel_data = [m for m in excel_data if m.get("worksheet") == TEST_SHEET]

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
    used_amounts: Dict[Any, Set[str]] = {year: set() for year in years}

    to_extract = [m for m in excel_data if not _is_calculated_subtotal(m)]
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
    source_link = settings.sharepoint_link + state.get("pdf_file_name", "").replace(" ", "%20")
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
        top_p=getattr(settings, "llm_top_p", 1.0),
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
        query = _build_retrieval_query(var or "", worksheet, desc)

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
                docs = [
                    d for d in docs[:rerank_top_n]
                    if not _is_company_statement_text(d.page_content or "")
                ]

            context_docs: List[Document] = list(primary_docs)
            seen = set()
            for doc in docs:
                if _is_company_statement_text(doc.page_content or ""):
                    continue
                key = (doc.metadata.get("page_number"), doc.page_content)
                if key[0] in primary_pages or key in seen:
                    continue
                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
                for d in context_docs
            )
            already_extracted = _format_already_extracted(answers_by_year, worksheet)

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(
                        user_prompt,
                        years,
                        context,
                        already_extracted=already_extracted,
                    )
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
                    used_amounts=used_amounts,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(f"rag_recovery metric '{var}' error: {exc}")
            logger.exception("rag_recovery failed for %s", var)

    _compute_income_statement_subtotals(answers_by_year, excel_data, errors)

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

### RAG RECOVERY PROMPT
```python
from typing import Optional

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs
for a CreditLens / RaboDet-style template.

Use ONLY the supplied document context. Do not invent, extrapolate, or use external knowledge.

## Consolidated only
- Prefer consolidated statements and consolidated notes.
- Ignore parent / company / standalone figures when consolidated figures exist in the context.
- If a chunk is clearly a "Company Statement" (parent only) and a consolidated line for the same item exists, use the consolidated line.

## How to use each template metric
For every variable you receive: Variable name and Description.
1. The Description is the source of truth. Read it fully before extracting.
2. Extract only what the Description includes; exclude what it excludes.
3. If Description and report wording differ, follow the Description’s meaning, not a superficial name match.
4. If no line clearly satisfies the Description → "N/A".

## Synonyms
Allow common financial synonyms (revenue/net sales/turnover; wages/salaries; etc.) only when the Description is still satisfied.
Never use a synonym match to justify taking a total, subtotal, or neighboring row when the Description asks for a specific component.

## One amount → one metric (critical)
- Never assign the same non-zero reported amount to more than one template variable for the same year.
- Review the already-extracted values provided in the user prompt; if a number was already assigned to another variable for that year, do not reuse it.

## Multi-slot lines (Net Sales 1/2/3, Cost of Goods Sold 1/2/3, etc.)
- Fill slot 1 from the primary matching gross line when the Description is met.
- Fill slot 2 or 3 ONLY when the report has a separately captioned additional line that also satisfies that slot’s Description.
- If there is only one sales or COGS-type line, leave Net Sales 2/3 and COGS 2/3 as "N/A".
- Do not put interest income, finance income, or other P&L lines into Net Sales 2/3.

## Granularity (do not take totals when a component exists)
- Salaries / wages: prefer the pure salaries/wages line. Do not use "total wages and salaries" if that total includes share-based compensation and a separate salaries line exists in the notes.
- Share-based / options: use the share-based compensation line only for the share-options metric; do not also post it to pension or salaries.
- Depreciation vs amortisation: if the face shows only combined "Amortization and depreciation", use the note split (including both tangible PPE and right-of-use asset depreciation when applicable). If only combined exists, prefer N/A on the less clearly supported line rather than duplicating the combined total on both.
- Employees: prefer year-end total headcount (or year-end FTE if headcount is unavailable), not average headcount, unless the Description asks for average.

## Core extraction rules
1. One answer object per metric per comparative year in the context.
2. Prefer the face of the primary consolidated statements over notes when both satisfy the Description; use notes when the Description needs a split not shown on the face.
3. Always return an answer for every requested variable:
   - Found: answer, confidence, page_number, source_fields, source_heading, source_text.
   - Not found or unclear: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
4. Never force a match.
5. Narrative statements that no impairment, provision, or loss occurred (with no table line) must be returned as "N/A", not "0".

## Reading financial tables
- Respect year columns, units (e.g. thousands), and full row labels.
- Prefer a complete row (label + values) over a fragment.
- Do not rescale printed amounts.

## Sign convention
- Income statement costs, expenses, losses, depreciation, amortisation, impairments, interest paid, taxes → parentheses, e.g. "(1,234)".
- Revenue, income, gains, interest received → positive, e.g. "1,234".
- Never use a minus sign; use parentheses for negatives.
- A dash on an existing financial statement line means zero → "0".

## Output
Return a single JSON object matching the MultiYearExtractionResponse schema.
No text outside the JSON.
For found values set page_number, source_heading, source_text (exact row + figures + year), and source_fields (report line name used).
"""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: list,
    context: str,
    already_extracted: Optional[str] = None,
) -> str:
    valid_years = [y for y in (years or []) if y is not None]
    year_instruction = (
        f"Return one answer object for each year in: {valid_years}."
        if valid_years
        else "Extract the most recent period available."
    )
    used_block = (
        f"Already extracted in this worksheet (do not reuse these amounts):\n{already_extracted}\n\n"
        if already_extracted
        else ""
    )
    return (
        f"Extract the following variable:\n{user_prompt}\n\n"
        f"{year_instruction}\n\n"
        f"{used_block}"
        f"Use only the document context below.\n\n"
        f"Document context:\n{context}"
    )
```
