### RAG_RECOVERY_NODE
```python
"""RAG recovery for financial spreading extraction."""

import json
import logging
import math
import os
import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)
from prompts.user_prompt import get_user_prompt


logger = logging.getLogger(__name__)

TEST_WORKSHEET = "Income_Statement" # Set 'None' to run all worksheets.

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])(?:\()?-?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?(?:\))?"
)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<!\w)(?:\(?-?\d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?\)?|"
    r"[+-]?\d{3,}(?:\.\d+)?%?)(?!\w)"
)
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
_COMPANY_SECTION_START_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)
_CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)
_PRIMARY_STATEMENT_RE = re.compile(
    r"\bconsolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|balance\s+sheets?)\b",
    re.IGNORECASE,
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|notes?\s+to\s+the\s+"
    r"(?:consolidated\s+)?financial\s+statements)",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?)\b",
    re.IGNORECASE,
)

_LAYOUT_PREPARATION_SYSTEM_PROMPT = """
You prepare selected annual-report PDF page text for financial RAG indexing.
Your task is document-structure preparation only. Do not perform financial
metric extraction, calculations, interpretation, summarization or correction.

Return valid JSON only, using this structure:
{
  "pages": [
    {
      "page_number": 193,
      "chunks": [
        {
          "chunk_type": "table",
          "section_heading": "Financial statement or note heading",
          "table_title": "Exact table title, if present",
          "units": "Exact stated units, if present",
          "continues_from_previous_page": false,
          "continues_on_next_page": false,
          "content": "Markdown representation of this structural section"
        }
      ]
    }
  ]
}

Preparation requirements:
- Keep each page associated with its supplied PDF page_number.
- Separate distinct tables and narrative sections into separate chunks.
- Keep side-by-side tables separate, even when they appear on one page.
- Preserve headings, subheadings, table titles, units, footnotes and note
  references that explain the content.
- Preserve every table row, row order, column and reported value.
- Preserve reporting-year labels and the relationship between each value
  and its original row and column.
- Preserve hierarchical or grouped column headings. Express each complete
  column path clearly, rather than flattening away parent headings.
- Repeat the complete column headers when splitting a long table into
  multiple contiguous row groups.
- Keep a table continuation on its original page. Use the same table title
  and mark the continuation fields when the page text supports this.
- Keep the original wording of narrative text. Do not paraphrase it.
- Represent tables as readable Markdown tables. Use one row per source row.
- Do not combine rows, remove repeated labels, calculate totals, change
  signs, convert units, normalize values or infer missing information.
- Do not invent a heading, row, value, unit, reporting period or footnote.
- If the page contains no table, return one or more narrative chunks.
- If a page contains both tables and narrative text, preserve both.
- Aim for chunks near the supplied target character size. For long tables,
  split only between rows and repeat the full headers in each chunk.
- Include all source information. If the layout is ambiguous, preserve the
  extracted text faithfully in a narrative chunk rather than guessing.
""".strip()


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        number = float(value)
        if not math.isfinite(number):
            return default
        return int(number)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value or 0.0)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    return build_hyperlink(_safe_int(page_number, -1), source_link)


def _normalize_name(value: str) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _normalize_text(value: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", str(value or "")),
    ).strip().casefold()


def _format_source_fields(raw_fields: Any, answer: str) -> List[str]:
    fields = [
        str(field).strip()
        for field in (raw_fields or [])
        if str(field).strip()
    ]
    if not fields:
        return []

    answer_text = str(answer or "").strip()
    formatted = []
    for field in fields:
        has_value = any(
            separator in field for separator in ("–", "—", " - ")
        )
        if has_value and re.search(r"\d", field):
            formatted.append(field)
        elif (
            answer_text
            and answer_text.upper() not in {"N/A", "NA", "NONE"}
            and len(fields) == 1
        ):
            formatted.append(f"{field} – {answer_text}")
        else:
            formatted.append(field)
    return formatted


def _page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text") or page.get("content") or page.get("page_content") or ""
    )


def _page_number(page: Dict[str, Any]) -> int:
    raw_page = page.get("page_number")
    if raw_page is None:
        raw_page = page.get("page")
    return _safe_int(raw_page, -1)


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        _COMPANY_STATEMENT_RE.search(head)
        and not _CONSOLIDATED_HINT_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone company statements and their following notes."""
    has_consolidated = any(
        _CONSOLIDATED_HINT_RE.search(_page_text(page)[:1500])
        for page in pages
    )

    if not has_consolidated:
        return [
            page for page in pages
            if not _is_company_statement_text(_page_text(page))
        ]

    filtered = []
    in_company_section = False
    for page in pages:
        text = _page_text(page)
        head = text[:1500]
        if (
            _COMPANY_SECTION_START_RE.search(head)
            and not _CONSOLIDATED_HINT_RE.search(head)
        ):
            in_company_section = True
        if in_company_section or _is_company_statement_text(text):
            continue
        filtered.append(page)
    return filtered


def _primary_statement_page_numbers(
    pages: List[Dict[str, Any]],
) -> set:
    primary_pages = set()
    for page in pages:
        if _PRIMARY_STATEMENT_RE.search(_page_text(page)[:2500]):
            page_number = _page_number(page)
            if page_number >= 0:
                primary_pages.add(page_number)
    return primary_pages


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


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _parse_layout_response(response: Any) -> Optional[Dict[str, Any]]:
    response_text = _response_text(response)
    if not response_text:
        return None

    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        response_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        response_text = fenced.group(1)

    start = response_text.find("{")
    end = response_text.rfind("}")
    if start < 0 or end <= start:
        return None

    try:
        payload = json.loads(response_text[start:end + 1])
    except json.JSONDecodeError:
        logger.warning("Layout preparation returned invalid JSON")
        return None
    return payload if isinstance(payload, dict) else None


def _numeric_fingerprints(text: str, page_number: int) -> set:
    fingerprints = set()
    for token in _NUMBER_TOKEN_RE.findall(text or ""):
        is_negative = (
            (token.startswith("(") and token.endswith(")"))
            or token.startswith("-")
        )
        digits = re.sub(r"\D", "", token)
        if not digits or digits == str(page_number):
            continue
        fingerprints.add((digits.lstrip("0") or "0", is_negative))
    return fingerprints


def _chunk_content(chunk: Dict[str, Any], page_number: int) -> str:
    content = str(
        chunk.get("content") or chunk.get("markdown") or chunk.get("text") or ""
    ).strip()
    if not content:
        return ""

    headings = [f"PDF page: {page_number}"]
    for key, label in (
        ("section_heading", "Section"),
        ("table_title", "Table"),
        ("units", "Units"),
    ):
        value = str(chunk.get(key) or "").strip()
        if value and value.casefold() not in content.casefold():
            headings.append(f"{label}: {value}")
    return "\n".join(headings + [content])


def _structural_documents(
    page_number: int,
    page: Dict[str, Any],
    chunks: Any,
) -> List[Document]:
    if not isinstance(chunks, list):
        return []

    documents = []
    categories = page.get("categories") or []
    category_text = (
        ",".join(str(value) for value in categories)
        if isinstance(categories, list)
        else str(categories)
    )

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        content = _chunk_content(chunk, page_number)
        if not content:
            continue

        metadata = {
            "page_number": page_number,
            "source_page": page_number,
            "chunk_type": str(chunk.get("chunk_type") or "narrative"),
            "section_heading": str(chunk.get("section_heading") or ""),
            "table_title": str(chunk.get("table_title") or ""),
            "units": str(chunk.get("units") or ""),
            "continues_from_previous_page": bool(
                chunk.get("continues_from_previous_page", False)
            ),
            "continues_on_next_page": bool(
                chunk.get("continues_on_next_page", False)
            ),
            "is_structured": True,
            "is_company": False,
            "categories": category_text,
        }
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def _fallback_page_documents(
    page: Dict[str, Any],
    splitter: RecursiveCharacterTextSplitter,
    chunk_size: int,
    reason: str,
) -> List[Document]:
    text = _page_text(page)
    if not text.strip():
        return []

    page_number = _page_number(page)
    categories = page.get("categories") or []
    category_text = (
        ",".join(str(value) for value in categories)
        if isinstance(categories, list)
        else str(categories)
    )
    metadata = {
        "page_number": page_number,
        "source_page": page_number,
        "chunk_type": "raw_fallback",
        "section_heading": "",
        "table_title": "",
        "units": "",
        "is_structured": False,
        "is_company": False,
        "categories": category_text,
        "preparation_fallback": reason[:200],
    }

    if len(text) <= chunk_size:
        return [Document(page_content=text, metadata=metadata)]
    return splitter.create_documents([text], metadatas=[metadata])


def _page_batches(
    pages: List[Dict[str, Any]],
    batch_size: int,
    max_input_chars: int,
) -> List[List[Dict[str, Any]]]:
    batches = []
    current = []
    current_chars = 0

    for page in pages:
        text_length = len(_page_text(page))
        if current and (
            len(current) >= batch_size
            or current_chars + text_length > max_input_chars
        ):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(page)
        current_chars += text_length

    if current:
        batches.append(current)
    return batches


def _prepare_layout_aware_chunks(
    selected_pages: List[Dict[str, Any]],
    preparation_llm: Any,
    chunk_size: int,
    chunk_overlap: int,
    batch_size: int,
    max_input_chars: int,
    errors: List[str],
) -> List[Document]:
    """Prepare page text as table-aware and narrative structural chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    prepared_docs = []

    batches = _page_batches(
        selected_pages,
        max(1, batch_size),
        max(chunk_size, max_input_chars),
    )
    for batch in batches:
        page_inputs = [
            {
                "page_number": _page_number(page),
                "text": _page_text(page),
            }
            for page in batch
        ]
        prompt = (
            f"Prepare these PDF pages into structural chunks. Target chunk "
            f"size: approximately {chunk_size} characters.\n\n"
            "Return one entry per supplied page and do not merge page numbers.\n"
            "INPUT PAGES:\n"
            f"{json.dumps(page_inputs, ensure_ascii=False)}"
        )

        try:
            response = preparation_llm.invoke([
                SystemMessage(content=_LAYOUT_PREPARATION_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            payload = _parse_layout_response(response)
        except Exception as exc:
            payload = None
            logger.exception("Layout preparation failed for a page batch")
            errors.append(f"Layout preparation failed: {exc}")

        page_results = {}
        if payload:
            for page_result in payload.get("pages", []) or []:
                if not isinstance(page_result, dict):
                    continue
                result_page = _safe_int(page_result.get("page_number"), -1)
                if result_page >= 0:
                    page_results[result_page] = page_result.get("chunks", [])

            if not page_results and len(batch) == 1:
                page_results[_page_number(batch[0])] = payload.get("chunks", [])

        for page in batch:
            page_number = _page_number(page)
            original_text = _page_text(page)
            chunks = page_results.get(page_number, [])
            documents = _structural_documents(page_number, page, chunks)

            if documents:
                prepared_text = "\n".join(doc.page_content for doc in documents)
                source_numbers = _numeric_fingerprints(original_text, page_number)
                prepared_numbers = _numeric_fingerprints(prepared_text, page_number)
                missing_numbers = source_numbers - prepared_numbers
                coverage = (
                    1.0 - len(missing_numbers) / len(source_numbers)
                    if source_numbers else 1.0
                )
                if coverage < 0.98:
                    reason = (
                        f"numeric coverage check failed ({coverage:.1%}); "
                        "original page text retained"
                    )
                    errors.append(f"Page {page_number}: {reason}")
                    documents = []
                else:
                    logger.debug(
                        "Prepared page %s into %s structural chunks",
                        page_number,
                        len(documents),
                    )

            if not documents:
                reason = "LLM output unavailable or incomplete"
                prepared_docs.extend(
                    _fallback_page_documents(
                        page, splitter, chunk_size, reason
                    )
                )
                logger.warning(
                    "Using raw-text fallback for PDF page %s", page_number
                )
            else:
                prepared_docs.extend(documents)

    return prepared_docs


def _build_inmemory_index(
    prepared_docs: List[Document],
    embedding_model: AzureOpenAIEmbeddings,
) -> Optional[Chroma]:
    if not prepared_docs:
        return None

    ids = [f"doc_{index:06d}" for index in range(len(prepared_docs))]
    return Chroma.from_documents(
        prepared_docs,
        embedding_model,
        ids=ids,
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _label_terms(
    variable: str,
    description: str = "",
    formula: str = "",
    remarks: str = "",
) -> List[str]:
    source = " ".join((variable, description, formula, remarks))
    terms = re.findall(r"[a-z][a-z0-9&'/-]{2,}", _normalize_text(source))
    stop_words = {
        "the", "and", "for", "from", "with", "this", "that", "when",
        "where", "which", "into", "only", "must", "should", "their",
        "them", "then", "than", "amount", "amounts", "reported",
        "reporting", "period", "periods", "metric", "value", "values",
        "source", "sources", "financial", "information", "relevant",
        "identify", "identified", "include", "including", "exclude",
        "excluding", "return", "unless", "applicable", "extract",
        "extraction", "select", "selected", "provide", "provided",
    }
    unique_terms = list(dict.fromkeys(
        term for term in terms if term not in stop_words
    ))
    return unique_terms[:40]


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    variable = str(metric.get("variable") or "").replace("_", " ").strip()
    worksheet = str(metric.get("worksheet") or "").replace("_", " ").strip()
    description = str(metric.get("description") or "").strip()
    formula = str(metric.get("formula") or "").strip()
    remarks = str(metric.get("remarks") or "").strip()

    parts = [variable, worksheet]
    if description:
        parts.append(description[:1800])
    if formula:
        parts.append(f"Formula: {formula}")
    if remarks:
        parts.append(f"Remarks: {remarks}")
    return " ".join(part for part in parts if part)


def _table_structure_score(text: str) -> float:
    if not text:
        return 0.0

    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0

    numeric_lines = sum(1 for line in lines if _NUMBER_RE.search(line))
    multi_number_lines = sum(
        1 for line in lines if len(_NUMBER_RE.findall(line)) >= 2
    )
    year_hits = len(_YEAR_RE.findall(text))
    unit_hits = 1.0 if _UNIT_RE.search(text) else 0.0
    header_hits = 1.0 if _TABLE_HINT_RE.search(text) else 0.0
    density = numeric_lines / len(lines)
    multi = multi_number_lines / len(lines)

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
    normalized = _normalize_text(text)
    hits = sum(1 for label in labels if label in normalized)
    return min(hits / min(len(labels), 8), 1.0)


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def _cross_encoder_scores(
    docs: List[Document],
    query: str,
    model_name: str,
) -> List[float]:
    if not docs:
        return []
    try:
        model = _reranker(model_name)
        scores = model.predict([(query, doc.page_content) for doc in docs])
        return [float(score) for score in scores]
    except Exception:
        logger.exception("cross-encoder rerank failed; falling back to zeros")
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-9:
        return [0.5 for _ in values]
    return [(value - low) / (high - low) for value in values]


def rerank_financial_chunks(
    docs: List[Document],
    query: str,
    *,
    variable: str,
    description: str,
    formula: str,
    remarks: str,
    model_name: str,
    top_n: int,
    w_semantic: float = 0.65,
    w_table: float = 0.15,
    w_label: float = 0.20,
) -> List[Document]:
    docs = [
        doc for doc in docs
        if not _is_company_statement_text(doc.page_content or "")
    ]
    if not docs:
        return []

    labels = _label_terms(variable, description, formula, remarks)
    semantic = _minmax(_cross_encoder_scores(docs, query, model_name))
    scored = []

    for index, doc in enumerate(docs):
        table_score = _table_structure_score(doc.page_content or "")
        if (doc.metadata or {}).get("is_structured"):
            table_score = max(table_score, 0.65)
        score = (
            w_semantic * semantic[index]
            + w_table * table_score
            + w_label * _label_match_score(doc.page_content or "", labels)
        )
        page_number = _safe_int((doc.metadata or {}).get("page_number"), 0)
        scored.append((score, page_number, doc))

    scored.sort(
        key=lambda item: (
            -round(item[0], 4),
            item[1],
            item[2].page_content or "",
        )
    )
    return [doc for _, _, doc in scored[:top_n]]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []
    for year, items in answers_by_year.items():
        entries = []
        for item in items:
            if (
                item.get("worksheet") != worksheet
                or item.get("answer") in (None, "", "N/A")
                or _safe_float(item.get("confidence")) < 0.85
            ):
                continue
            entries.append(f"{item.get('variable')}={item.get('answer')}")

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
    source_link: str,
) -> None:
    match_variable = getattr(match, "variable", None)
    match_worksheet = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)
    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return
    if _normalize_name(match_variable) != _normalize_name(metric.get("variable")):
        return
    if _normalize_name(match_worksheet) != _normalize_name(metric.get("worksheet")):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )
    if str(answer).upper() in {"N/A", "NA", "", "NONE"}:
        return

    confidence = _safe_float(getattr(match, "confidence", 0.0))
    page_number = _safe_int(getattr(match, "page_number", -1), -1)

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable"))
            == _normalize_name(match_variable)
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(match_worksheet)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = answer
            item["confidence"] = confidence
            item["source_fields"] = _format_source_fields(
                getattr(match, "source_fields", None),
                str(answer),
            )
            item["source_heading"] = getattr(match, "source_heading", None)
            item["source_text"] = getattr(match, "source_text", None) or ""
            item["page_number"] = page_number
            item["formula"] = metric.get("formula")
            item["source_link"] = _safe_hyperlink(page_number, source_link)
            item["rag_extracted"] = "Yes"
            item["retrieved_chunks"] = [
                {
                    "page_number": _safe_int(
                        doc.metadata.get("page_number"), -1
                    ),
                    "content": doc.page_content,
                }
                for doc in retrieved_docs
            ]
            break


def _build_deterministic_llm(settings: Any):
    base_llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )
    try:
        return base_llm.bind(temperature=0.0, seed=42)
    except Exception:
        return base_llm.bind(temperature=0.0)


def _context_for_document(document: Document) -> str:
    metadata = document.metadata or {}
    page_number = _safe_int(metadata.get("page_number"), -1)
    details = [f"Page {page_number}"]
    for key, label in (
        ("section_heading", "Section"),
        ("table_title", "Table"),
        ("units", "Units"),
    ):
        value = str(metadata.get(key) or "").strip()
        if value:
            details.append(f"{label}: {value}")
    return f"[{'; '.join(details)}]\n{document.page_content}"


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    excel_data: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    vectorstore: Chroma,
    primary_docs: List[Document],
    structured_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
    retry_years_by_metric: Optional[Dict[Tuple[str, str], List[Any]]] = None,
) -> None:
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_model = settings.rag_rerank_model
    w_semantic = float(getattr(settings, "rag_rerank_w_semantic", 0.65))
    w_table = float(getattr(settings, "rag_rerank_w_table", 0.15))
    w_label = float(getattr(settings, "rag_rerank_w_label", 0.20))
    retriever = vectorstore.as_retriever(search_kwargs={"k": retrieve_k})

    for metric in metrics:
        variable = metric.get("variable") or ""
        description = metric.get("description") or ""
        formula = metric.get("formula") or ""
        remarks = metric.get("remarks") or ""
        worksheet = metric.get("worksheet") or ""
        metric_key = (str(worksheet), str(variable))
        metric_years = (
            retry_years_by_metric.get(metric_key, years)
            if retry_years_by_metric is not None
            else years
        )
        query = _build_retrieval_query(metric)
        user_prompt = get_user_prompt([metric])

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = rerank_financial_chunks(
                    docs,
                    query,
                    variable=variable,
                    description=description,
                    formula=formula,
                    remarks=remarks,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                    w_semantic=w_semantic,
                    w_table=w_table,
                    w_label=w_label,
                )
            else:
                docs = [
                    doc for doc in docs[:rerank_top_n]
                    if not _is_company_statement_text(doc.page_content or "")
                ]

            context_docs: List[Document] = list(primary_docs)
            primary_pages = {
                _safe_int(doc.metadata.get("page_number"), -1)
                for doc in primary_docs
            }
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
                _context_for_document(doc) for doc in context_docs
            )
            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
            )
            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(
                        user_prompt=user_prompt,
                        years=metric_years,
                        context=context,
                        excel_data=excel_data,
                        worksheet=worksheet,
                        already_extracted=already_extracted,
                        metric=metric,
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
                    years=metric_years,
                    retrieved_docs=docs,
                    source_link=source_link,
                )
        except Exception as exc:
            errors.append(
                f"rag_recovery metric '{variable}' error: {exc}"
            )
            logger.exception("rag_recovery failed for %s", variable)


def _metric_missing_years(
    metric: Dict[str, Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> List[Any]:
    missing_years = []
    worksheet = _normalize_name(metric.get("worksheet"))
    variable = _normalize_name(metric.get("variable"))

    for year, items in answers_by_year.items():
        matching = next(
            (
                item for item in items
                if _normalize_name(item.get("worksheet")) == worksheet
                and _normalize_name(item.get("variable")) == variable
            ),
            None,
        )
        if matching is None or str(matching.get("answer") or "").upper() in {
            "", "N/A", "NA", "NONE"
        }:
            missing_years.append(year)
    return missing_years


def _prepare_primary_documents(
    selected_pages: List[Dict[str, Any]],
    prepared_docs: List[Document],
) -> List[Document]:
    primary_page_numbers = _primary_statement_page_numbers(selected_pages)
    primary_docs = []

    for document in prepared_docs:
        page_number = _safe_int(
            (document.metadata or {}).get("page_number"), -1
        )
        if page_number not in primary_page_numbers:
            continue
        metadata = dict(document.metadata or {})
        metadata["is_primary"] = True
        primary_docs.append(
            Document(page_content=document.page_content, metadata=metadata)
        )
    return primary_docs


def rag_recovery(state: FinancialGraphState) -> dict:
    template_data = list(state.get("excel_data", []) or [])
    if TEST_WORKSHEET:
        template_data = [
            item for item in template_data
            if item.get("worksheet") == TEST_WORKSHEET
        ]

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number")
            if page.get("page_number") is not None
            else page.get("page"),
            0,
        ),
        reverse=True,
    )
    selected_pages = _filter_consolidated_pages(selected_pages[::-1])[::-1]
    errors = list(state.get("errors", []) or [])

    excel_data = [
        item for item in template_data
        if item.get("variable")
        and str(item.get("variable")).strip().casefold()
        not in {"table_name", "table_description"}
    ]

    if not selected_pages:
        empty = [_empty_answer(metric) for metric in excel_data]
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
        year: [_empty_answer(metric) for metric in excel_data]
        for year in years
    }
    to_extract = sorted(
        excel_data,
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
            str(metric.get("variable") or ""),
        ),
    )

    if not to_extract:
        latest = years[0] if years else None
        answers = answers_by_year.get(latest, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "use_rag": False,
            "errors": errors,
        }

    settings = get_settings()
    source_link = (
        settings.sharepoint_link
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )
    chunk_size = _safe_int(settings.rag_chunk_size, 2000)
    chunk_overlap = _safe_int(settings.rag_chunk_overlap, 200)
    top_k = _safe_int(settings.rag_similarity_top_k, 10)
    rerank_top_n = max(_safe_int(settings.rag_rerank_top_n, 8), 8)
    retrieve_mult = max(
        _safe_int(getattr(settings, "rag_retrieve_multiplier", 1), 1),
        1,
    )
    retrieve_k = max(top_k * retrieve_mult, 20)
    layout_batch_size = _safe_int(
        getattr(settings, "rag_layout_batch_size", 2), 2
    )
    layout_max_input_chars = _safe_int(
        getattr(settings, "rag_layout_max_input_chars", 12000), 12000
    )

    try:
        llm = _build_deterministic_llm(settings)
        prepared_docs = _prepare_layout_aware_chunks(
            selected_pages=selected_pages,
            preparation_llm=llm,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=layout_batch_size,
            max_input_chars=layout_max_input_chars,
            errors=errors,
        )
        if not prepared_docs:
            return {
                "errors": errors + [
                    "rag_recovery: no structural or fallback chunks were prepared"
                ],
                "use_rag": False,
            }

        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                settings.azure_openai_api_version,
            ),
        )
        vectorstore = _build_inmemory_index(prepared_docs, embedding_model)
        if vectorstore is None:
            return {
                "errors": errors + ["rag_recovery: failed to build index"],
                "use_rag": False,
            }
    except Exception as exc:
        logger.exception("Failed to prepare structural chunks or build index")
        return {
            "errors": errors + [f"Failed to prepare/index report pages: {exc}"],
            "use_rag": False,
        }

    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )
    primary_docs = _prepare_primary_documents(selected_pages, prepared_docs)

    _extract_metric_pass(
        metrics=to_extract,
        excel_data=excel_data,
        years=years,
        answers_by_year=answers_by_year,
        vectorstore=vectorstore,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    still_missing = []
    retry_years_by_metric: Dict[Tuple[str, str], List[Any]] = {}
    for metric in to_extract:
        missing_years = _metric_missing_years(metric, answers_by_year)
        if missing_years:
            still_missing.append(metric)
            key = (
                str(metric.get("worksheet") or ""),
                str(metric.get("variable") or ""),
            )
            retry_years_by_metric[key] = missing_years

    if still_missing:
        _extract_metric_pass(
            metrics=still_missing,
            excel_data=excel_data,
            years=years,
            answers_by_year=answers_by_year,
            vectorstore=vectorstore,
            primary_docs=primary_docs,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            retrieve_k=retrieve_k * 2,
            rerank_top_n=rerank_top_n + 4,
            errors=errors,
            retry_years_by_metric=retry_years_by_metric,
        )

    latest = years[0] if years else None
    answers = answers_by_year.get(latest, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }

```

### rag_recovery_prompt.py
```python


"""Generic RAG recovery prompts for financial spreading extraction."""

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """
You are a senior financial spreading analyst responsible for extracting
financial information from annual reports and mapping it into a financial
spreading template.

The financial spreading template is the primary source of instructions
for determining what each metric represents and how it should be extracted.

## 1. Template-Driven Extraction

- Follow the requested metric name, description, formula, priority,
  and metric-specific Additional Rules supplied in the template.
- Treat the Additional Rules for the current metric as mandatory
  extraction instructions.
- Apply only the instructions relevant to the current metric.
- Do not introduce classifications or assumptions that conflict
  with the template instructions.
- Do not rely on hardcoded company-specific or worksheet-specific
  extraction assumptions.
- Do not extract metrics that have not been requested.
- If the template explicitly identifies a metric as not an extraction
  target, return N/A.
- Do not treat the mere presence of a formula as proof that a metric
  is calculation-only. Follow the explicit template instructions.

## 2. Source Selection and Accounting Classification

- Use the supplied financial report context as the source of truth.
- Prefer audited financial information when available.
- Determine the required reporting scope from the metric and template.
- Prefer consolidated financial statements and their supporting notes
  when consolidated information is required.
- Do not use standalone parent-company information when consolidated
  information is required.
- Use primary financial statements for directly reported amounts
  and supporting notes for detailed breakdowns and components.
- Select sources based on their accounting meaning, reporting period,
  and measurement basis rather than wording similarity alone.
- Distinguish income statement amounts, balance sheet balances,
  cash flow amounts, and movements in equity.
- Do not substitute a related but different financial item.

## 3. Reporting Period Identification

- Identify the reporting period associated with every extracted value.
- Extract each requested reporting period independently.
- Match values to the requested fiscal years.
- Distinguish annual, interim, quarterly and comparative figures.
- Do not assign a value to a year unless the reporting period
  is supported by the supplied context.
- Do not use values from one reporting period to fill another.
- When multiple reporting periods are presented, select the value
  corresponding to the requested year.

## 4. Units and Presentation

- Preserve the units and scale reported in the financial report.
- Identify whether figures are presented in units, thousands,
  millions or another scale.
- Identify whether a value represents an amount, percentage,
  ratio, quantity or another measurement.
- Do not perform unit conversions unless explicitly required
  by the template.
- Do not combine values expressed in incompatible units.
- Preserve the reported numerical precision where possible.

## 5. Financial Sign Conventions

- Follow the sign convention specified by the template,
  formula and Additional Rules.
- Preserve the economic direction of the reported amount.
- Do not change signs merely because a source statement presents
  expenses, gains or losses differently.
- Apply consistent signs when combining or calculating components.
- Do not assume that every financial statement line follows
  the same sign convention.
- Preserve the appropriate sign for tax benefits, credits,
  gains and losses.

## 6. Component-Based Extraction and Calculations

- Follow the template instructions to determine whether a metric
  should be extracted directly or calculated.
- Identify and verify every required component before calculating
  a combined or residual amount.
- Preserve the original source descriptions and component amounts.
- Show the calculation and its components in source_fields.
- Do not calculate a value using incomplete or unsupported components.
- Do not replace a reported figure with a calculated figure unless
  the template explicitly requires it.
- Do not copy a reported subtotal into a metric explicitly designated
  as calculation-only.
- Leave calculation-only metrics for the calculation engine.
- Do not assume that the presence of a formula alone means that
  the source value must be ignored.

## 7. Avoiding Double Counting

- Do not assign the same underlying component to multiple metrics
  unless the template explicitly permits it.
- Check whether a component is already included in another
  extracted metric or reported total.
- Do not deduct or include the same component more than once.
- Respect the scope and composition of reported totals and subtotals.
- Do not assume that two metrics represent the same component
  merely because their numerical values are identical.
- The same reported amount may legitimately support different metrics
  when their definitions and source evidence justify it.
- Do not reject a valid amount solely because it was extracted
  for another metric.

## 8. Strict Source Grounding

- Extract only values supported by the supplied financial report.
- Do not use external knowledge, assumptions or unsupported estimates.
- Do not infer values from percentages, narrative examples,
  unrelated disclosures or unsupported assumptions.
- Review all relevant retrieved context before selecting a value.
- Do not assume that an undisclosed component is zero.
- When multiple similar amounts exist, select the amount that
  best satisfies the metric definition and Additional Rules.
- Verify the accounting classification, reporting period,
  source statement and measurement basis.
- Return N/A when the requested amount cannot be reliably identified
  or when the available context does not provide sufficient evidence.

## 9. Metric-Specific Additional Rules

- Apply the Additional Rules supplied for the current metric.
- Follow specific instructions for source selection, interpretation,
  exclusions, calculations and sign conventions.
- When the Additional Rules specify a source priority, follow it.
- When the Additional Rules require multiple components, verify
  that all required components have been considered.
- When the Additional Rules explicitly prohibit an extraction,
  return N/A rather than selecting a similar reported amount.
- When the Additional Rules specify that no qualifying amount
  is disclosed, return N/A.
- Do not apply instructions belonging to unrelated metrics.
- Do not invent additional metric-specific requirements.

## 10. Evidence and Traceability

- Every extracted value must be supported by the supplied context.
- Identify the exact financial statement line, note or disclosure
  supporting the extracted value.
- Populate source_fields with the exact source descriptions
  and corresponding reported values.
- For calculated or combined amounts, include all relevant
  components and the calculation in source_fields.
- Populate source_text with the relevant source text and figures
  supporting the extracted value.
- Populate source_heading with the relevant statement, note
  or disclosure heading when available.
- Provide the physical PDF page number where the supporting
  information appears in the supplied context.
- Do not fabricate page numbers, source descriptions
  or supporting evidence.
- Keep source evidence relevant to the requested metric and period.

## 11. Missing or Ambiguous Information

- Return N/A when the requested value cannot be reliably identified.
- Return N/A when the required source information is unavailable.
- Return N/A when the required components are incomplete
  and cannot be established from the supplied context.
- Return N/A when multiple possible values exist and the correct
  value cannot be determined.
- Do not infer missing components from unrelated disclosures.
- Do not treat missing information as zero.
- When returning N/A, use page_number = -1 and source_fields = [].
- Do not fabricate source evidence for N/A results.

## 12. Final Validation

Before returning an extraction, verify:

- The selected value matches the requested metric definition.
- The applicable template Additional Rules have been followed.
- The reporting period and units are correct.
- The source is appropriate for the metric's accounting nature.
- The reporting scope is correct.
- The sign convention is consistent with the template.
- All required components have been considered.
- No unsupported or unrelated components have been included.
- The source evidence supports the returned value.
- The page number corresponds to the supporting evidence.
- Any calculation has been performed only when permitted
  by the template.

## 13. Output Requirements

- Follow the required structured response schema.
- Return one result for each requested reporting period.
- Return only the requested metric.
- Ensure extracted values, reporting years and source evidence
  are consistent with each other.
- When extraction is not permitted or reliable, return N/A
  using the required missing-value conventions.
"""


def get_metric_additional_rules(
    excel_data: List[Dict[str, Any]],
    worksheet: str,
    variable: str,
    metric: Optional[Dict[str, Any]] = None,
) -> str:
    """Return Additional Rules for the current metric."""

    if metric is not None:
        rules = metric.get("additional_rules")

        if isinstance(rules, str):
            return rules.strip()

    for item in excel_data:
        if (
            str(item.get("worksheet") or "").strip() == worksheet.strip()
            and str(item.get("variable") or "").strip() == variable.strip()
        ):
            rules = item.get("additional_rules")

            if isinstance(rules, str):
                return rules.strip()

            return ""

    return ""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    excel_data: List[Dict[str, Any]],
    worksheet: str = "",
    already_extracted: str = "",
    metric: Optional[Dict[str, Any]] = None,
) -> str:
    """Build the human prompt for one metric extraction request."""

    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_instruction = (
            f"Target fiscal years: {valid_years}\n"
            "Return one answer for each requested fiscal year."
        )
    else:
        year_instruction = (
            "Identify the most recent reporting period available "
            "in the supplied context."
        )

    metric = metric or {}
    worksheet = worksheet or str(metric.get("worksheet") or "")
    variable = str(metric.get("variable") or "").strip()

    additional_rules = get_metric_additional_rules(
        excel_data=excel_data,
        worksheet=worksheet,
        variable=variable,
        metric=metric,
    )

    metric_details = user_prompt.strip()

    if not metric_details:
        metric_details = (
            f"Worksheet: {worksheet}\n"
            f"Variable: {variable}"
        )

        description = str(metric.get("description") or "").strip()
        formula = str(metric.get("formula") or "").strip()

        if description:
            metric_details += f"\nDescription: {description}"

        if formula:
            metric_details += f"\nFormula: {formula}"

    priority = metric.get("priority") or metric.get("Priority")
    if priority is not None and str(priority).strip():
        metric_details += f"\nPriority: {str(priority).strip()}"

    remarks = str(metric.get("remarks") or "").strip()
    if remarks:
        metric_details += f"\nRemarks: {remarks}"

    extracted_block = ""

    if already_extracted.strip():
        extracted_block = (
            "\nPreviously extracted amounts for this worksheet "
            "(use only as a cross-check for possible component overlap):\n"
            f"{already_extracted.strip()}\n"
            "Do not reject an amount solely because the same numerical "
            "value appears in another metric. Verify whether the "
            "underlying source component is actually duplicated.\n"
        )

    return f"""
TASK
Extract the requested financial spreading metric from the supplied
financial report context.

REPORTING PERIODS
{year_instruction}

WORKSHEET
{worksheet}

TARGET METRIC
{metric_details}

METRIC-SPECIFIC ADDITIONAL RULES
{additional_rules if additional_rules else "No Additional Rules provided."}

{extracted_block}

FINANCIAL REPORT CONTEXT
{context}

EXTRACTION INSTRUCTIONS
- Extract only the requested metric.
- Treat the metric's Additional Rules as mandatory instructions.
- Use the source that best matches the metric's accounting meaning.
- Review relevant statement and note disclosures before selecting
  a value.
- Match every value to the correct reporting period.
- Preserve the reported units and apply the template sign convention.
- Verify all required components before calculating a combined amount.
- Provide supporting source_fields, source_text and source_heading.
- Return N/A when extraction is prohibited, unsupported,
  incomplete or ambiguous.
- For N/A, set page_number = -1 and source_fields = [].
- Do not extract unrelated financial information.
"""

```

### user_prompt.py
```python

"""Build the dynamic user prompt for financial metric extraction."""


def get_user_prompt(metrics: list) -> str:
    """Format metric details for the RAG extraction prompt."""
    if not metrics:
        return ""

    prompt_sections = []

    for metric in metrics:
        worksheet = metric.get("worksheet") or ""
        variable = metric.get("variable") or ""
        description = metric.get("description") or ""
        formula = metric.get("formula") or ""

        section = [
            f"Worksheet: {worksheet}",
            f"Variable: {variable}",
        ]

        if description:
            section.append(f"Description: {description}")

        if formula:
            section.append(f"Formula: {formula}")

        prompt_sections.append("\n".join(section))

    return "\n\n".join(prompt_sections)

```

### read_creditlens_template.py
```python

"""Read CreditLens template metrics and extraction instructions."""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def _get_cell_value(row: pd.Series, column: str):
    """Return a normalized cell value."""
    value = row.get(column)

    if value is None or pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    return value


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """Read metric definitions and Additional Rules from Excel."""
    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, dataframe in creditlens_dfs.items():
            dataframe.columns = [
                str(column).strip()
                for column in dataframe.columns
            ]

            for _, row in dataframe.iterrows():
                variable = _get_cell_value(row, "Variable")

                if not variable or variable in {
                    "table_name",
                    "table_description",
                }:
                    continue

                metric = {
                    "worksheet": worksheet_name,
                    "row_id": _get_cell_value(row, "No"),
                    "variable": variable,
                    "description": _get_cell_value(
                        row, "Description"
                    ),
                    "formula": _get_cell_value(row, "Formula"),
                    "remarks": _get_cell_value(row, "Remarks"),
                    "additional_rules": _get_cell_value(
                        row, "Additional Rules"
                    ),
                }

                creditlens_metrics.append(metric)

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as exc:
        return {
            "excel_data": [],
            "errors": [
                f"Excel read error: {str(exc)}"
            ],
        }

```
