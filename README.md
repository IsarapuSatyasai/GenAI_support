### rag_recovery.py

```python

from typing import Any, Dict, List, Optional, Tuple, Set
import logging
import math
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

from prompts.rag_recovery_config import (
    TEST_WORKSHEET,
    YEAR_RE as _YEAR_RE,
    NUMBER_RE as _NUMBER_RE,
    TABLE_HINT_RE as _TABLE_HINT_RE,
    UNIT_RE as _UNIT_RE,
    COMPANY_STATEMENT_RE as _COMPANY_STATEMENT_RE,
    COMPANY_SECTION_START_RE as _COMPANY_SECTION_START_RE,
    CONSOLIDATED_HINT_RE as _CONSOLIDATED_HINT_RE,
    WORKSHEET_PRIMARY_TYPES as _WORKSHEET_PRIMARY_TYPES,
    QUERY_EXPANSIONS as _QUERY_EXPANSIONS,
    DOMAIN_TERMS as _DOMAIN_TERMS,
    INCOME_STATEMENT_EXPENSE_VARS as _INCOME_STATEMENT_EXPENSE_VARS,
)

logger = logging.getLogger(__name__)

def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return default
        return int(f)
    except (TypeError, ValueError):
        return default


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    pg = _safe_int(page_number, -1)
    return build_hyperlink(pg, source_link)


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


def _format_signed(value: float) -> str:
    return f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"


def _format_source_fields(raw_fields: Any, answer: str) -> List[str]:
    fields = [str(f).strip() for f in (raw_fields or []) if str(f).strip()]
    if not fields:
        return []
    clean_val = str(answer or "").strip().strip("()-")
    formatted = []
    for f in fields:
        if any(sep in f for sep in ("–", "—", " - ")) and re.search(r"\d", f):
            formatted.append(f)
        elif clean_val and clean_val.upper() not in {"N/A", "NA", "NONE"} and len(fields) == 1:
            formatted.append(f"{f} – {clean_val}")
        else:
            formatted.append(f)
    return formatted


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]
    if _COMPANY_STATEMENT_RE.search(head):
        if _CONSOLIDATED_HINT_RE.search(head):
            return False
        return True
    return False


def _filter_consolidated_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Exclude standalone parent/company financial statement pages (and all subsequent
    company-note pages) once consolidated financial statements are present."""
    has_consolidated = any(
        _CONSOLIDATED_HINT_RE.search(
            (p.get("text") or p.get("content") or p.get("page_content") or "")[:1500]
        )
        for p in pages
    )
    if not has_consolidated:
        return [
            p for p in pages
            if not _is_company_statement_text(
                p.get("text") or p.get("content") or p.get("page_content") or ""
            )
        ]

    filtered = []
    in_company_section = False
    for p in pages:
        text = p.get("text") or p.get("content") or p.get("page_content") or ""
        head = text[:1500]
        if _COMPANY_SECTION_START_RE.search(head) and not _CONSOLIDATED_HINT_RE.search(head):
            in_company_section = True
        if in_company_section or _is_company_statement_text(text):
            continue
        filtered.append(p)
    return filtered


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
        raw_pg = page.get("page_number") if page.get("page_number") is not None else page.get("page")
        page_no = _safe_int(raw_pg, -1)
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


def _primary_docs_for_worksheet(primary_docs: List[Document], worksheet: str) -> List[Document]:
    hints = _WORKSHEET_PRIMARY_TYPES.get(worksheet)
    if hints is None:
        return primary_docs
    if not hints:
        return []
    matched = []
    for doc in primary_docs:
        first_line = next(
            (ln.strip().lower() for ln in (doc.page_content or "").splitlines() if ln.strip()),
            "",
        )
        if any(h in first_line for h in hints):
            matched.append(doc)
    return matched


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = metric_meta.get("formula")
    return formula is not None and str(formula).strip() not in ("", "None", "null")


def _is_calculated_subtotal(metric_meta: Dict[str, Any]) -> bool:
    if metric_meta.get("worksheet") != "Income_Statement":
        return False
    return _has_formula(metric_meta) or (
        _normalize_name(metric_meta.get("variable")) == "net income before extraordinaries"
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
        raw_pg = page.get("page_number") if page.get("page_number") is not None else page.get("page")
        page_no = _safe_int(raw_pg, -1)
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
    ids = [f"doc_{i:06d}" for i in range(len(docs))]
    return Chroma.from_documents(
        docs,
        embedding_model,
        ids=ids,
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _label_terms(variable: str, description: str = "") -> List[str]:
    terms = []
    t = _normalize_text(variable)
    if t and t not in {"other", "type", "currency", "name"}:
        terms.append(t)
    expansion = _QUERY_EXPANSIONS.get(_normalize_name(variable), "")
    for source_txt in (expansion, description):
        norm_src = _normalize_text(source_txt)
        if norm_src:
            for token in re.findall(r"[a-z][a-z\-/]{3,}", norm_src):
                if token in _DOMAIN_TERMS:
                    terms.append(token)
    seen, out = set(), []
    for x in terms:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _build_retrieval_query(variable: str, worksheet: str, description: str) -> str:
    expansion = _QUERY_EXPANSIONS.get(_normalize_name(variable), "")
    base = [variable or "", (worksheet or "").replace("_", " "), expansion]
    extra = [t for t in _label_terms(variable, description) if t != _normalize_text(variable)][:5]
    return " ".join(p for p in base + extra if p).strip()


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
    if _is_company_statement_text(doc.page_content or ""):
        return -0.5
    base = 0.15 if (doc.metadata.get("is_primary") or _CONSOLIDATED_HINT_RE.search(text_head)) else 0.0
    if "metadata" in ws and ("company_metadata" in cats or "auditor_report" in cats):
        return base + 0.15
    if "income" in ws and ("income_statement" in cats or "notes_income" in cats):
        return base + 0.12
    if "off_balance" in ws and ("notes_balance" in cats or "other_financial_notes" in cats):
        return base + 0.12
    if any(k in ws for k in ("asset", "current_assets", "fixed")) and (
        "balance_sheet" in cats or "notes_balance" in cats
    ):
        return base + 0.12
    if any(k in ws for k in ("liab", "provision", "worth", "equity", "capital")) and (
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
        page_no = _safe_int((doc.metadata or {}).get("page_number"), 0)
        scored.append((final, page_no, doc))

    scored.sort(key=lambda x: (-round(x[0], 4), x[1], x[2].page_content or ""))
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
            and float(it.get("confidence") or 0.0) >= 0.85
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
    used_amounts: Dict[Tuple[Any, str], Set[str]],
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

    worksheet = metric.get("worksheet") or ""
    amount_key = _normalize_amount_key(str(raw_answer))
    if amount_key and worksheet != "report_metadata":
        used = used_amounts.setdefault((year, worksheet), set())
        if amount_key in used:
            return
        used.add(amount_key)

    try:
        confidence = float(getattr(match, "confidence", 0) or 0)
        if math.isnan(confidence) or math.isinf(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0

    page_number = _safe_int(getattr(match, "page_number", -1), -1)

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable")) == _normalize_name(match_var)
            and _normalize_name(item.get("worksheet")) == _normalize_name(match_ws)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = raw_answer
            item["confidence"] = confidence
            item["source_fields"] = _format_source_fields(
                getattr(match, "source_fields", None),
                str(raw_answer),
            )
            item["source_heading"] = getattr(match, "source_heading", None)
            item["source_text"] = getattr(match, "source_text", None) or ""
            item["page_number"] = page_number
            item["formula"] = metric.get("formula")
            item["source_link"] = _safe_hyperlink(page_number, source_link)
            item["rag_extracted"] = "Yes"
            item["retrieved_chunks"] = [
                {
                    "page_number": _safe_int(d.metadata.get("page_number"), -1),
                    "content": d.page_content,
                }
                for d in retrieved_docs
            ]
            break


def _enforce_income_statement_signs(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> None:
    for items in answers_by_year.values():
        for item in items:
            if item.get("worksheet") != "Income_Statement":
                continue
            if _normalize_name(item.get("variable")) not in _INCOME_STATEMENT_EXPENSE_VARS:
                continue
            raw = str(item.get("answer") or "").strip()
            if not raw or raw.upper() in {"N/A", "NA", "NONE", "0"}:
                continue
            if not (raw.startswith("(") and raw.endswith(")")):
                cleaned = raw.lstrip("-").strip()
                if cleaned and cleaned != "0":
                    item["answer"] = f"({cleaned})"


def _clear_item(item: Dict[str, Any]) -> None:
    item["answer"] = "N/A"
    item["page_number"] = -1
    item["source_fields"] = []
    item["source_link"] = "N/A"
    item["source_text"] = None
    item["formula"] = None


def _reconcile_income_statement_lines(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    errors: List[str],
) -> None:
    for year, items in answers_by_year.items():
        by_var = {
            _normalize_name(it.get("variable")): it
            for it in items
            if it.get("worksheet") == "Income_Statement"
        }

        pension_item = by_var.get("pension costs & empl benefit - cash")
        other_labour_item = by_var.get("other labour costs")
        if pension_item and other_labour_item:
            pension_val = _signed_number(pension_item.get("answer"))
            other_labour_val = _signed_number(other_labour_item.get("answer"))
            other_fields = _normalize_text(" ".join(other_labour_item.get("source_fields") or []))
            if (
                pension_val is not None
                and other_labour_val is not None
                and "pension" in other_fields
                and abs(other_labour_val) > abs(pension_val)
            ):
                adjusted = other_labour_val - pension_val
                other_labour_item["answer"] = _format_signed(adjusted)
                other_labour_item["formula"] = "reconciled residual"
                errors.append(
                    f"Other Labour Costs ({year}) adjusted by removing pension: {other_labour_item['answer']}"
                )

        gen_item = by_var.get("general costs")
        third_party_item = by_var.get("3rd party svc's (sub-contr work)")
        lease_item = by_var.get("operating lease payments")
        if gen_item:
            gen_val = _signed_number(gen_item.get("answer"))
            raw_gen_fields = gen_item.get("source_fields") or []
            gen_fields = _normalize_text(" ".join(raw_gen_fields))
            if gen_val is not None and "other operating expenses" in gen_fields:
                gross_other_opex = None
                for sf in raw_gen_fields:
                    if "other operating expenses" in _normalize_text(sf):
                        m_num = re.search(r"(\d[\d,.]*)", sf)
                        if m_num:
                            gross_other_opex = float(m_num.group(1).replace(",", ""))
                            break

                third_val = (
                    _signed_number(third_party_item.get("answer"))
                    if third_party_item
                    else None
                )
                lease_val = (
                    _signed_number(lease_item.get("answer"))
                    if lease_item
                    else None
                )

                # Guard against double-deduction when the LLM already subtracted contractor/lease costs
                already_reduced = (
                    gross_other_opex is not None
                    and abs(abs(gen_val) - gross_other_opex) > 5.0
                )
                if not already_reduced:
                    deducted = 0.0
                    extra_sources = []
                    if third_val is not None and abs(gen_val) > abs(third_val):
                        deducted += third_val
                        extra_sources.extend(third_party_item.get("source_fields") or [])
                    if lease_val is not None and abs(gen_val - deducted) > abs(lease_val):
                        deducted += lease_val
                        extra_sources.extend(lease_item.get("source_fields") or [])

                    if deducted != 0.0:
                        gen_item["answer"] = _format_signed(gen_val - deducted)
                        gen_item["formula"] = "reconciled residual"
                        gen_item["source_fields"] = _format_source_fields(
                            list(raw_gen_fields) + extra_sources,
                            gen_item["answer"],
                        )
                        errors.append(
                            f"General Costs ({year}) adjusted to residual: {gen_item['answer']}"
                        )

        # Prevent lease interest expense from double-counting when Finance expense is already netted
        fin_cash_item = by_var.get("income from other finan assets - cash")
        int_paid_noncash = by_var.get("interest paid - non-cash")
        if fin_cash_item and int_paid_noncash:
            fin_fields = _normalize_text(" ".join(fin_cash_item.get("source_fields") or []))
            ip_nc_val = _signed_number(int_paid_noncash.get("answer"))
            ip_nc_blob = _normalize_text(
                " ".join(int_paid_noncash.get("source_fields") or [])
                + " "
                + str(int_paid_noncash.get("source_heading") or "")
                + " "
                + str(int_paid_noncash.get("source_text") or "")
            )
            if (
                ip_nc_val is not None
                and "finance expense" in fin_fields
                and ("lease" in ip_nc_blob or "interest expense" in ip_nc_blob)
            ):
                _clear_item(int_paid_noncash)
                errors.append(
                    f"Interest Paid - non-cash ({year}) cleared because Finance expense already nets lease interest"
                )

        
        tax_cash_item = by_var.get("income tax - cash")
        tax_noncash_item = by_var.get("income tax - non-cash")
        if tax_cash_item and tax_noncash_item:
            tc_val = _signed_number(tax_cash_item.get("answer"))
            tnc_val = _signed_number(tax_noncash_item.get("answer"))
            tc_fields = _normalize_text(" ".join(tax_cash_item.get("source_fields") or []))
            if (
                tc_val is not None
                and tnc_val is not None
                and "current" not in tc_fields
                and abs(tc_val) > abs(tnc_val)
            ):
                tax_cash_item["answer"] = _format_signed(tc_val - tnc_val)
                tax_cash_item["formula"] = "reconciled residual"
                errors.append(
                    f"Income Tax - cash ({year}) adjusted by removing deferred tax: {tax_cash_item['answer']}"
                )

        forex_gains = by_var.get("forex gains")
        forex_losses = by_var.get("forex losses")
        if forex_gains and forex_losses:
            fg_val = _signed_number(forex_gains.get("answer"))
            fl_val = _signed_number(forex_losses.get("answer"))
            if fg_val is not None and fl_val is not None and abs(fl_val) > abs(fg_val):
                _clear_item(forex_gains)
                errors.append(
                    f"Forex Gains ({year}) cleared because net Forex Losses ({forex_losses['answer']}) applies"
                )

        for post_ni_var in (
            "dividends - share capital",
            "dividends - personal withdrawals",
            "dividends - preferred stock",
            "dividends - member capital",
            "adjustment to retained earnings",
        ):
            div_item = by_var.get(post_ni_var)
            if div_item and div_item.get("answer") not in (None, "", "N/A"):
                src_blob = _normalize_text(
                    " ".join(div_item.get("source_fields") or [])
                    + " "
                    + str(div_item.get("source_heading") or "")
                    + " "
                    + str(div_item.get("source_text") or "")
                )
                if "changes in equity" in src_blob or "retained earnings" in src_blob:
                    _clear_item(div_item)


def _compute_income_statement_subtotals(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    excel_data: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    rows = sorted(
        (m for m in excel_data if m.get("worksheet") == "Income_Statement"),
        key=lambda m: _safe_int(m.get("row_id"), 0),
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
                item["answer"] = _format_signed(value)
                item["formula"] = "calculated subtotal"
                item["confidence"] = 1.0
                errors.append(f"{m['variable'].strip()} ({year}) calculated: {item['answer']}")
            if cumulative:
                running = value
            section, section_count = 0.0, 0
            if _normalize_name(m.get("variable")) == "net income":
                cumulative = False


def _build_deterministic_llm(settings: Any):
    base_llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )
    try:
        return base_llm.bind(temperature=0.0, seed=42)
    except Exception:
        return base_llm.bind(temperature=0.0)


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
    vectorstore: Chroma,
    primary_docs: List[Document],
    structured_llm: Any,
    settings: Any,
    source_link: str,
    template_data: List[Dict[str, Any]],
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_model = settings.rag_rerank_model
    w_semantic = float(getattr(settings, "rag_rerank_w_semantic", 0.45))
    w_table = float(getattr(settings, "rag_rerank_w_table", 0.25))
    w_label = float(getattr(settings, "rag_rerank_w_label", 0.20))
    w_section = float(getattr(settings, "rag_rerank_w_section", 0.10))

    retriever = vectorstore.as_retriever(search_kwargs={"k": retrieve_k})

    for metric in metrics:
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

            sheet_primary_docs = _primary_docs_for_worksheet(primary_docs, worksheet)
            sheet_primary_pages = {d.metadata["page_number"] for d in sheet_primary_docs}

            context_docs: List[Document] = list(sheet_primary_docs)
            seen = set()
            for doc in docs:
                if _is_company_statement_text(doc.page_content or ""):
                    continue
                key = (doc.metadata.get("page_number"), doc.page_content)
                if key[0] in sheet_primary_pages or key in seen:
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
                        [
                            item for item in template_data
                            if item.get("worksheet") == worksheet
                        ],
                        worksheet=worksheet,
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


def rag_recovery(state: FinancialGraphState) -> dict:
    template_data = list(state.get("excel_data", []) or [])
    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda p: (
            _safe_int(
                p.get("page_number")
                if p.get("page_number") is not None
                else p.get("page"),
                0,
            ),
            p.get("text") or p.get("content") or p.get("page_content") or "",
        ),
    )
    selected_pages = _filter_consolidated_pages(selected_pages)
   
    selected_pages.reverse()
    errors = list(state.get("errors", []) or [])

    if TEST_WORKSHEET:
        template_data = [
            item for item in template_data
            if item.get("worksheet") == TEST_WORKSHEET
        ]

    excel_data = [
        item for item in template_data
        if item.get("variable")
        and item.get("rule_type") != "general"
        and item.get("variable") not in {"table_name", "table_description"}
    ]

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
    used_amounts: Dict[Tuple[Any, str], Set[str]] = {}

    to_extract = sorted(
        (m for m in excel_data if not _is_calculated_subtotal(m)),
        key=lambda m: (
            str(m.get("worksheet") or ""),
            _safe_int(m.get("row_id"), 0),
            str(m.get("variable") or ""),
        ),
    )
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
    chunk_size = _safe_int(settings.rag_chunk_size, 2000)
    chunk_overlap = _safe_int(settings.rag_chunk_overlap, 200)
    top_k = _safe_int(settings.rag_similarity_top_k, 10)
    page_char_limit = _safe_int(getattr(settings, "rag_page_char_limit", 4000), 4000)
    rerank_top_n = max(_safe_int(settings.rag_rerank_top_n, 8), 8)
    retrieve_mult = max(_safe_int(getattr(settings, "rag_retrieve_multiplier", 1), 1), 1)
    retrieve_k = max(top_k * retrieve_mult, 20)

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
    except Exception as exc:
        return {
            "errors": errors + [f"Failed to build index: {exc}"],
            "use_rag": False,
        }

    llm = _build_deterministic_llm(settings)
    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )

    primary_docs = _primary_statement_docs(selected_pages)

    # Pass 1: primary deterministic extraction pass
    _extract_metric_pass(
        metrics=to_extract,
        years=years,
        answers_by_year=answers_by_year,
        used_amounts=used_amounts,
        vectorstore=vectorstore,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        template_data=template_data,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )
    still_missing = [
        m for m in to_extract
        if all(
            it.get("answer") == "N/A"
            for y_items in answers_by_year.values()
            for it in y_items
            if _normalize_name(it.get("variable")) == _normalize_name(m.get("variable"))
            and _normalize_name(it.get("worksheet")) == _normalize_name(m.get("worksheet"))
        )
    ]
    if still_missing:
        _extract_metric_pass(
            metrics=still_missing,
            years=years,
            answers_by_year=answers_by_year,
            used_amounts=used_amounts,
            vectorstore=vectorstore,
            primary_docs=primary_docs,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            template_data=template_data,
            retrieve_k=retrieve_k * 2,
            rerank_top_n=rerank_top_n + 4,
            errors=errors,
        )

    _enforce_income_statement_signs(answers_by_year)
    _reconcile_income_statement_lines(answers_by_year, errors)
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

### select_pages_llm.py

```python
"""Select relevant annual report pages using an LLM in batches."""

from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 12000
CONFIDENCE_THRESHOLD = 0.70


class PageDecision(BaseModel):
    """Structured decision for one annual report page."""

    page_number: int = Field(
        description="Original physical PDF page number."
    )
    is_relevant: bool = Field(
        description="Whether the page is relevant to financial spreading."
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description="Confidence in the page selection decision."
    )
    categories: List[str] = Field(
        default_factory=list,
        description=(
            "Relevant categories such as income_statement, "
            "balance_sheet, cash_flow, notes, accounting_policies, "
            "auditor_report, or company_metadata."
        )
    )
    matched_metrics: List[str] = Field(
        default_factory=list,
        description="CreditLens template variables supported by this page."
    )
    reason: str = Field(
        description="Explanation based on the actual page content."
    )


class BatchPageSelectionDecision(BaseModel):
    """Structured decisions for a batch of PDF pages."""

    decisions: List[PageDecision] = Field(
        description="One independent decision for every supplied PDF page."
    )


def _get_page_number(page_record: Dict[str, Any], index: int) -> int:
    """Get the original physical PDF page number."""

    page_number = page_record.get("page_number")
    if page_number is not None:
        try:
            return int(page_number)
        except (TypeError, ValueError):
            pass

    metadata = page_record.get("metadata") or {}
    if isinstance(metadata, dict):
        metadata_number = metadata.get("page_number")
        if metadata_number is not None:
            try:
                return int(metadata_number)
            except (TypeError, ValueError):
                pass

        metadata_page = metadata.get("page")
        if metadata_page is not None:
            try:
                return int(metadata_page) + 1
            except (TypeError, ValueError):
                pass

    return index + 1


def _get_page_record(page: Any) -> tuple[Dict[str, Any], str]:
    """Normalize a LangChain Document or dictionary page."""

    if isinstance(page, dict):
        page_record = dict(page)
        page_text = (
            page.get("text")
            or page.get("page_content")
            or page.get("content")
            or ""
        )
    else:
        metadata = getattr(page, "metadata", {}) or {}
        page_record = {"metadata": metadata}
        page_text = getattr(page, "page_content", "") or ""

    return page_record, str(page_text).strip()


def _build_template_context(excel_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prepare CreditLens metrics for the LLM."""

    metrics = []

    for metric in excel_data:
        variable = str(metric.get("variable") or "").strip()
        if not variable:
            continue

        metrics.append({
            "worksheet": metric.get("worksheet", ""),
            "variable": variable,
            "description": metric.get("description", ""),
            "formula": metric.get("formula", ""),
            "remarks": metric.get("remarks", ""),
        })

    return metrics


def _build_messages(
    batch_content: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
) -> List[Any]:
    """Build the LLM prompt for a batch of PDF pages."""

    system_prompt = """
You are an expert financial document analyst.

Determine whether each annual report PDF page is relevant
to extracting information for a CreditLens financial spreading
template.

Evaluate every page independently using the supplied
CreditLens metrics and the actual page content.

Consider:
- Income statements and profit and loss information
- Balance sheets and financial position
- Cash flow statements
- Changes in equity
- Financial statement notes
- Accounting policies relevant to financial figures
- Auditor reports
- Company information relevant to the financial report

Consider tables, financial figures, explanatory notes, and
continuation pages.

Do not select a page merely because it contains generic
financial terminology.

A page can be relevant even when its terminology differs
from the CreditLens variable names, provided its context
supports the financial information required.

Do not invent information that is absent from the page.
If evidence is unclear, do not confidently classify it as relevant.

Evaluate each supplied page separately. Do not combine
the decisions of multiple pages.

Return exactly one decision for each supplied page.
Preserve the original PDF page number in every decision.
"""

    pages_text = "\n\n".join(
        f"""
PDF PAGE NUMBER: {item["page_number"]}

PAGE CONTENT:
{item["text"]}
"""
        for item in batch_content
    )

    human_prompt = f"""
CreditLens template metrics:
{template_metrics}

Evaluate the following PDF pages independently:

{pages_text}
"""

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Select relevant PDF pages using the connected LLM in batches."""

    llm = state.get("llm")
    pdf_pages = state.get("pdf_pages", []) or []
    excel_data = state.get("excel_data", []) or []
    errors = list(state.get("errors", []) or [])

    if llm is None:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["LLM is not available. Run connect_llm first."],
        }

    if not pdf_pages:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No parsed PDF pages were provided."],
        }

    if not excel_data:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No CreditLens template metrics were provided."],
        }

    template_metrics = _build_template_context(excel_data)
    if not template_metrics:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No usable CreditLens template metrics were provided."],
        }

    structured_llm = (
        llm.with_structured_output(BatchPageSelectionDecision)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )

    selected_pages = []
    page_decisions = []

    for start in range(0, len(pdf_pages), BATCH_SIZE):
        batch_pages = pdf_pages[start:start + BATCH_SIZE]
        batch_content = []

        for index, page in enumerate(batch_pages, start=start):
            page_record, full_text = _get_page_record(page)
            page_number = _get_page_number(page_record, index)

            if not full_text:
                errors.append(
                    f"Page {page_number}: No text available for evaluation."
                )
                continue

            batch_content.append({
                "page_number": page_number,
                "text": full_text[:MAX_PAGE_CHARACTERS],
                "full_text": full_text,
                "page_record": page_record,
            })

        if not batch_content:
            continue

        try:
            response = structured_llm.invoke(
                _build_messages(batch_content, template_metrics)
            )
            decisions = response.decisions

            decision_map = {
                decision.page_number: decision
                for decision in decisions
            }
            expected_page_numbers = {
                item["page_number"] for item in batch_content
            }
            returned_page_numbers = set(decision_map)

            missing_pages = expected_page_numbers - returned_page_numbers
            unexpected_pages = returned_page_numbers - expected_page_numbers

            if missing_pages:
                errors.append(
                    f"Batch starting at page {batch_content[0]['page_number']}: "
                    f"Missing decisions for pages {sorted(missing_pages)}."
                )

            if unexpected_pages:
                errors.append(
                    f"Batch starting at page {batch_content[0]['page_number']}: "
                    f"Unexpected page numbers {sorted(unexpected_pages)}."
                )

            for item in batch_content:
                page_number = item["page_number"]
                decision = decision_map.get(page_number)
                if decision is None:
                    continue

                decision_data = decision.model_dump()
                page_record = item["page_record"]
                categories = decision.categories or []
                matched_metrics = decision.matched_metrics or []

                page_record.update({
                    "page_number": page_number,
                    "text": item["full_text"],
                    "page_content": item["full_text"],
                    "categories": categories,
                    "matched_metrics": matched_metrics,
                    "llm_selected": decision.is_relevant,
                    "llm_confidence": decision.confidence,
                    "llm_categories": categories,
                    "llm_matched_metrics": matched_metrics,
                    "llm_selection_reason": decision.reason,
                })

                page_decisions.append(decision_data)

                if (
                    decision.is_relevant
                    and decision.confidence >= CONFIDENCE_THRESHOLD
                ):
                    selected_pages.append(page_record)

                print(
                    f"Page {page_number}: "
                    f"selected={decision.is_relevant}, "
                    f"confidence={decision.confidence}"
                )

        except Exception as exc:
            errors.append(
                f"Batch starting at page {batch_content[0]['page_number']} "
                f"failed: {exc}"
            )

    selected_pages.sort(key=lambda page: page["page_number"])
    page_decisions.sort(key=lambda decision: decision["page_number"])

    print("Batch size:", BATCH_SIZE)
    print("Total PDF pages:", len(pdf_pages))
    print("LLM requests:", (len(pdf_pages) + BATCH_SIZE - 1) // BATCH_SIZE)
    print("LLM evaluated pages:", len(page_decisions))
    print("LLM selected page count:", len(selected_pages))
    print(
        "LLM selected page numbers:",
        [page["page_number"] for page in selected_pages],
    )

    return {
        "selected_pages": selected_pages,
        "llm_page_decisions": page_decisions,
        "errors": errors,
    }
```
