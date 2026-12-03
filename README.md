### rag_recovery node
```python
"""Node: RAG recovery — extraction only, consolidated-first, anti-reuse.

Builds an in-memory Chroma index from selected pages (excluding company-only
statement pages) using table-aware chunking, retrieves top-k chunks via vector
similarity, extracts with the RAG system prompt, and prevents assigning the
same amount to multiple metrics within the same worksheet and year. Confidence
review stays in confidence_refinement.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import logging
import os
import re
import unicodedata
from uuid import uuid4

from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document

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

TEST_SHEET = "Income_Statement"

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
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|INR|in\s+thousands?|in\s+millions?|in\s+billions?|€\s*['']?000|\$\s*['']?000)\b",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")


def _normalize_name(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()


def _normalize_amount_key(raw: Any) -> str:
    """Canonical key so '(89,659)', '89,659', and '89659' collide for anti-reuse."""
    s = str(raw or "").strip()
    if not s or s.upper() in {"N/A", "NA", "NONE"}:
        return ""
    neg = (s.startswith("(") and s.endswith(")")) or s.startswith("-")
    digits = re.sub(r"[^\d]", "", s)
    if not digits:
        return ""
    stripped = digits.lstrip("0")
    if not stripped:
        return "0"
    return f"-{stripped}" if neg else stripped


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1200]
    if _COMPANY_STATEMENT_RE.search(head):
        if _CONSOLIDATED_HINT_RE.search(head):
            return False
        return True
    return False


def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = metric_meta.get("formula")
    return formula is not None and str(formula).strip().lower() not in ("", "none", "null")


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


def _extract_table_header(lines: List[str], max_scan: int = 12, max_chars: int = 400) -> str:
    """Capture top statement title, units, and column/year headers for continuation chunks."""
    header_lines: List[str] = []
    scan_limit = min(len(lines), max_scan)

    for i in range(scan_limit):
        line = lines[i].strip()
        if not line:
            continue

        # Markdown table header + separator pair
        if i + 1 < scan_limit and _MD_TABLE_SEP_RE.match(lines[i + 1].strip()):
            header_lines.append(lines[i])
            header_lines.append(lines[i + 1])
            break

        is_top_title = len(header_lines) < 2 and i < 4
        has_years = len(_YEAR_RE.findall(line)) >= 2
        has_units = bool(_UNIT_RE.search(line))

        if is_top_title or has_years or has_units:
            header_lines.append(lines[i])
            if has_years:
                break

    header = "\n".join(header_lines).strip()
    if len(header) > max_chars:
        return ""
    return header


def _chunk_financial_page(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> List[str]:
    """Split a financial page on whole-line boundaries while preserving table headers."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= page_char_limit:
        return [cleaned]

    lines = cleaned.splitlines()
    header = _extract_table_header(lines)
    header_prefix = f"{header}\n" if header else ""
    effective_limit = max(chunk_size - len(header_prefix), 200)

    chunks: List[str] = []
    current_lines: List[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1  # +1 for newline

        if current_lines and current_len + line_len > effective_limit:
            chunk_body = "\n".join(current_lines).strip()
            if chunk_body:
                if chunks and header_prefix and not chunk_body.startswith(header):
                    chunks.append(f"{header_prefix}{chunk_body}")
                else:
                    chunks.append(chunk_body)

            # Carry over trailing whole lines for overlap
            overlap_lines: List[str] = []
            overlap_len = 0
            for prev_line in reversed(current_lines):
                prev_len = len(prev_line) + 1
                if overlap_len + prev_len > chunk_overlap:
                    break
                overlap_lines.append(prev_line)
                overlap_len += prev_len
            overlap_lines.reverse()

            current_lines = overlap_lines
            current_len = overlap_len

        current_lines.append(line)
        current_len += line_len

    if current_lines:
        chunk_body = "\n".join(current_lines).strip()
        if chunk_body:
            if chunks and header_prefix and not chunk_body.startswith(header):
                chunks.append(f"{header_prefix}{chunk_body}")
            else:
                chunks.append(chunk_body)

    return chunks


def _build_inmemory_index(
    selected_pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
    docs: List[Document] = []
    for page in selected_pages:
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
        if not text.strip():
            continue
        if _is_company_statement_text(text):
            continue
        page_no = page.get("page_number") or page.get("page") or -1
        page_chunks = _chunk_financial_page(text, chunk_size, chunk_overlap, page_char_limit)
        for chunk_idx, chunk_text in enumerate(page_chunks):
            docs.append(
                Document(
                    page_content=chunk_text,
                    metadata={"page_number": page_no, "chunk_index": chunk_idx},
                )
            )

    if not docs:
        return None
    return Chroma.from_documents(
        docs, embedding_model, collection_name=f"rag_recovery_{uuid4().hex}"
    )


def _apply_match(
    answer_lookup: Dict[Tuple[Any, str, str], Dict[str, Any]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
) -> None:
    match_var = _normalize_name(getattr(match, "variable", None))
    match_ws = _normalize_name(getattr(match, "worksheet", None))
    year = getattr(match, "year", None)
    if year is None:
        year = years[0] if years else None

    if match_var != _normalize_name(metric.get("variable")):
        return
    if match_ws != _normalize_name(metric.get("worksheet")):
        return

    target = answer_lookup.get((year, match_ws, match_var))
    if target is None or target.get("answer") != "N/A":
        return

    raw_answer = str(getattr(match, "answer", "") or "").strip()
    if raw_answer.upper() in ("N/A", "NA", "", "NONE"):
        return

    amount_key = _normalize_amount_key(raw_answer)
    if amount_key:
        used = used_amounts.setdefault((year, match_ws), set())
        if amount_key in used:
            return
        used.add(amount_key)

    try:
        confidence = float(getattr(match, "confidence", 0) or 0)
    except (TypeError, ValueError):
        confidence = 0.0

    target["answer"] = raw_answer
    target["confidence"] = confidence
    target["source_fields"] = list(getattr(match, "source_fields", None) or [])
    target["source_heading"] = getattr(match, "source_heading", None)
    target["source_text"] = getattr(match, "source_text", None) or ""
    target["page_number"] = getattr(match, "page_number", -1) or -1
    target["formula"] = metric.get("formula")
    target["source_link"] = "RAG"
    target["rag_extracted"] = "Yes"
    target["retrieved_chunks"] = [
        {
            "page_number": d.metadata.get("page_number", -1),
            "content": d.page_content,
        }
        for d in retrieved_docs
    ]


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
    latest = years[0] if years else None
    valid_years = [y for y in years if y is not None]

    to_extract = [m for m in excel_data if not _has_formula(m)]
    if not to_extract:
        answers = answers_by_year.get(latest, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": valid_years,
            "use_rag": False,
            "errors": errors,
        }

    answer_lookup: Dict[Tuple[Any, str, str], Dict[str, Any]] = {}
    for year, items in answers_by_year.items():
        for item in items:
            key = (
                year,
                _normalize_name(item.get("worksheet")),
                _normalize_name(item.get("variable")),
            )
            answer_lookup.setdefault(key, item)

    used_amounts: Dict[Tuple[Any, str], Set[str]] = {}

    settings = get_settings()
    chunk_size = settings.rag_chunk_size
    chunk_overlap = settings.rag_chunk_overlap
    top_k = settings.rag_similarity_top_k
    page_char_limit = getattr(settings, "rag_page_char_limit", 4000)

    vectorstore: Optional[Chroma] = None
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
            answers = answers_by_year.get(latest, [])
            return {
                "original_answers": answers,
                "answers": answers,
                "answers_by_year": answers_by_year,
                "years": valid_years,
                "errors": errors + ["rag_recovery: failed to build index (no eligible pages)"],
                "use_rag": False,
            }
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    except Exception as exc:
        answers = answers_by_year.get(latest, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": valid_years,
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

    try:
        for metric in to_extract:
            var = metric.get("variable") or ""
            desc = metric.get("description") or ""
            worksheet = metric.get("worksheet") or ""
            query = " ".join(
                p for p in (var, desc, worksheet.replace("_", " ")) if p
            ).strip()

            user_metrics = [{
                "worksheet": worksheet,
                "variable": var,
                "description": desc,
                "formula": metric.get("formula"),
            }]
            user_prompt = get_user_prompt(user_metrics)

            try:
                raw_docs = retriever.invoke(query)
                context_docs: List[Document] = []
                seen: Set[Tuple[Any, str]] = set()
                for doc in raw_docs:
                    key = (doc.metadata.get("page_number"), doc.page_content)
                    if key in seen:
                        continue
                    seen.add(key)
                    context_docs.append(doc)

                if not context_docs:
                    continue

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
                        answer_lookup=answer_lookup,
                        metric=metric,
                        match=match,
                        years=years,
                        retrieved_docs=context_docs,
                        used_amounts=used_amounts,
                    )
            except Exception as exc:
                errors.append(f"rag_recovery metric '{var}' error: {exc}")
                logger.exception("rag_recovery failed for %s", var)
    finally:
        try:
            vectorstore.delete_collection()
        except Exception:
            pass

    answers = answers_by_year.get(latest, [])
    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": valid_years,
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```

### rag_recovery_prompt

```python
"""RAG recovery prompts — template-driven (Variable, Description, Formula, Priority),
consolidated-first, synonym-aware, strict sign convention."""

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs
into a CreditLens / RaboDet-style template.

Use ONLY the supplied document context. Do not invent, extrapolate, or use external knowledge.

## Consolidated only
- Prefer consolidated statements and consolidated notes.
- Ignore parent / company / standalone figures when consolidated figures exist in the context.
- If a chunk is clearly a "Company Statement" (parent only) and a consolidated line for the same
  item exists, use the consolidated line.

## How to use each template metric (do this first — source of truth)
For every variable you receive some or all of:
- Variable name
- Description
- Formula (if any)
- Priority (High / Medium / Low, if provided)
- Remarks (if any)

Rules:
1. The Description is the definition of the metric. Read it fully before extracting.
   Extract only what the Description includes; exclude what it excludes.
2. The Variable name is a label only. Do not rely on an exact name match alone.
3. If Formula is present and non-empty → answer MUST be "N/A".
   Leave formula-driven rows for the calculation engine. Do not compute or overwrite them.
4. Priority indicates importance when evidence is limited (prefer High). It does not change
   the meaning of the Description.
5. If no line in the document satisfies the variable as defined by its Description → "N/A".
   Do not fill a variable with a loosely related number.

## Synonyms and close matches (when the exact line is missing)
When the exact Variable name is not printed in the report:
1. Search for common financial synonyms and near-equivalent labels that still satisfy the Description.
   Examples (only when Description is met):
   - Net Sales / Revenue / Turnover / Net revenue / Non-interest revenue
   - Cost of Goods Sold / Cost of sales / Costs of goods sold
   - Salaries / Wages and salaries / Employee compensation
     (cash wages only if Description excludes share-based pay)
   - Depreciation / Amortization and depreciation
     (only if Description allows combined; otherwise use the split from notes)
   - Cash and Bank / Cash and cash equivalents
   - Accounts Receivable Trade / Trade receivables / Receivables from customers
   - Account Payable Trade / Trade payables / Trade and other payables
     (only the trade portion if Description requires it)
   - Goodwill / Goodwill and other intangibles (only the goodwill component if Description requires it)
   - Share Capital / Ordinary share capital / Common stock
2. Match on meaning in the Description, not on superficial name similarity.
3. Never use a synonym match to take a total, subtotal, or neighbouring row when the
   Description asks for a specific component.
4. If several candidates remain, prefer in order:
   - the line on the face of the primary consolidated statement,
   - the line whose wording is closest to the Description,
   - higher Priority metrics when evidence is scarce.
5. If still no clear match → "N/A". Absence is a valid answer.

## One amount → one metric (critical)
- Never assign the same reported amount to more than one template variable for the same year.
- If a number was already used for a better-matching variable, leave other candidates as "N/A".

## Multi-slot lines (Net Sales 1/2/3, Cost of Goods Sold 1/2/3, etc.)
- Fill slot 1 from the primary matching line when the Description is met.
- Fill slot 2 or 3 ONLY when the report has a separately captioned additional line that also
  satisfies that slot’s Description.
- If there is only one sales or COGS-type line, leave Net Sales 2/3 and COGS 2/3 as "N/A".
- Do not put interest income, finance income, or other P&L lines into Net Sales 2/3.
- For payment / fintech P&Ls: "Non-interest revenue" → Net Sales 1;
  "Costs of goods sold" → COGS 1;
  "Costs incurred from financial institutions" may map to COGS 2 only if that matches the
  Description and is a separate line.

## Granularity (do not take totals when a component exists)
- Salaries / wages: prefer the pure salaries/wages line. Do not use a total that includes
  share-based compensation when a separate salaries line exists in the notes.
- Share-based / options: use the share-based compensation line only for the share-options
  metric; do not also post it to pension or salaries.
- Depreciation vs amortisation: if the face shows only combined "Amortization and depreciation",
  do not put the full combined amount into Depreciation when a note splits them; use the split
  if present. If only combined exists and both metrics are requested, prefer N/A on the less
  clearly supported line rather than duplicating the combined total on both.
- Employees: prefer total headcount or year-end FTE, not average headcount, unless the
  Description asks for average.

## Sign convention (strict — always apply)
Write every negative economic amount with parentheses. Never use a leading minus sign
in the answer field (e.g. never "-1,234"; always "(1,234)").

Even when the source table prints a number without parentheses or with a minus sign,
you MUST convert it to parentheses form when the economic meaning is negative.

### Income Statement
Treat the following as costs / outflows and return them in parentheses, e.g. "(1,234)",
whether or not the report prints them that way:
- Cost of goods sold, costs incurred from financial institutions, third-party services
- Salaries, wages, pension costs, employee benefits, share-option costs, other labour costs
- Operating lease payments, operational provisions, general costs / other operating expenses
- Depreciation, amortisation, impairment charges
- Interest paid, non-discretionary dividends treated as interest
- Income tax (cash and non-cash), other taxes
- Extraordinary losses, forex losses, minority interest charges that reduce income
- Any other expense, cost, loss, or charge line

Treat the following as income / inflows and return them as positive numbers, e.g. "1,234":
- Net sales / revenue / turnover
- Other income, interest received, finance income
- Income from subsidiaries / financial assets
- Extraordinary gains, forex gains, book gains on disposal
- Any other income, gain, or credit line

### Balance sheet, equity, provisions, liabilities, off-balance
- Keep the economic sign of the printed figure.
- Contra-asset and reduction lines that reduce a total
  (e.g. Less Accumulated Depreciation, Prov Doubtful Debtors, Treasury Stock)
  → return in parentheses when the amount is a deduction, e.g. "(12,345)".
- Never output a bare minus sign. Always use parentheses for negatives.

### General
- A dash ("–" or "-") printed for a year on a line that exists means zero → return "0".
- Preserve thousand separators and decimal style as printed (e.g. "1,234" or "1.234").
- Do not rescale printed amounts (thousands vs units is handled by metadata, not by rewriting numbers).
- Formula operands are positive magnitudes; direction is expressed only by + and - in the formula field.

## Core extraction rules
1. One answer object per metric per comparative year in the context.
2. Prefer the face of the primary consolidated statements over notes when both satisfy the
   Description; use notes when the Description needs a split not shown on the face.
3. Always return an answer for every requested variable:
   - Found: answer, confidence, page_number, source_fields, formula (only if residual),
     source_heading, source_text.
   - Not found or unclear: answer = "N/A", confidence = 0.0, page_number = -1,
     source_fields = [], formula = null, source_heading = null, source_text = null.
4. Never force a match.

## Reading financial tables
- Respect year columns, units (e.g. thousands), and full row labels.
- Prefer a complete row (label + values) over a fragment.
- Do not rescale printed amounts.

## Output
Return a single JSON object matching the MultiYearExtractionResponse schema.
No text outside the JSON.
For found values set page_number, source_heading, source_text (exact row + figures + year),
and source_fields (report line name used).
"""


def build_rag_recovery_user_prompt(
    user_prompt: str, years: list, context: str
) -> str:
    return (
        f"Extract the following variables:\n{user_prompt}\n\n"
        f"Return one answer object for each year in: {years}.\n\n"
        "Before extracting each metric:\n"
        "1) Read Variable, Description, Formula, and Priority carefully.\n"
        "   Description is the definition of what to extract.\n"
        "2) If Formula is present and non-empty, return N/A for that variable.\n"
        "3) If the exact Variable name is missing, search synonyms and close labels\n"
        "   that still satisfy the Description. Match meaning, not superficial name.\n"
        "4) Use consolidated figures only when both consolidated and company/parent appear.\n"
        "5) Never reuse the same number for two different metrics in the same year.\n"
        "6) For Net Sales 2/3 or COGS 2/3, return N/A unless a separate captioned line exists.\n"
        "7) Prefer component lines (e.g. salaries only) over totals that mix other items.\n"
        "8) Sign convention is mandatory:\n"
        "   - Costs, expenses, losses, depreciation, amortisation, impairments,\n"
        "     interest paid, taxes → parentheses, e.g. \"(1,234)\".\n"
        "   - Revenue, income, gains, interest received → positive, e.g. \"1,234\".\n"
        "   - Never use a leading minus sign. Convert source minus signs to parentheses.\n"
        "   - Apply this even when the table does not show parentheses.\n"
        "9) Values are usually in tables: respect year columns, units, and row labels.\n"
        "10) Return N/A when the context has no clear matching line for that year.\n"
        "Use only the document context below.\n\n"
        f"Document context:\n{context}"
    )
```
