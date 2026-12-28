### READ_CREDITLENS_TEMPLATE
```python

"""Read CreditLens template metrics and extraction instructions."""

import re
from typing import Any

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def _normalize_column_name(column: Any) -> str:
    """Normalize a column name for consistent lookup."""
    return re.sub(r"[^a-z0-9]", "", str(column).casefold())


def _get_cell_value(row: pd.Series, column: str):
    """Return a normalized cell value using flexible column matching."""
    target = _normalize_column_name(column)

    actual_column = next(
        (
            name for name in row.index
            if _normalize_column_name(name) == target
        ),
        None,
    )

    if actual_column is None:
        return None

    value = row.get(actual_column)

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


### RAG_RECOVERY_NODE
```python
"""Graph-integrated RAG recovery for financial spreading extraction."""

import json
import logging
import math
import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from custom_lcel_components.chunk import base_chunker
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.llm import create_llm
from custom_lcel_components.postretrieval import create_context_from_chunks
from custom_lcel_components.retrieval import retrieve_from_llama_store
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

TEST_WORKSHEET = "Income_Statement"
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(
    r"(?<![\w])(?:\()?-?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?(?:\))?"
)
NUMBER_TOKEN_RE = re.compile(
    r"(?<!\w)(?:\(?-?\d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?\)?|"
    r"[+-]?\d{3,}(?:\.\d+)?%?)(?!\w)"
)
COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
COMPANY_SECTION_START_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|"
    r"comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)
CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)
PRIMARY_STATEMENT_RE = re.compile(
    r"\bconsolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|"
    r"balance\s+sheets?)\b",
    re.IGNORECASE,
)
TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:consolidated\s+(?:statement|balance\s+sheet|"
    r"income|profit|cash\s*flow)|statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements)",
    re.IGNORECASE,
)
UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|AUD|CAD|JPY|INR|in\s+thousands?|"
    r"in\s+millions?)\b",
    re.IGNORECASE,
)

DEFAULT_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_SIMILARITY_TOP_K = 10
DEFAULT_RERANK_TOP_N = 8
DEFAULT_RETRIEVE_MULTIPLIER = 2
DEFAULT_LAYOUT_BATCH_SIZE = 2
DEFAULT_LAYOUT_MAX_INPUT_CHARS = 12000
DEFAULT_NUMERIC_COVERAGE_THRESHOLD = 0.98
DEFAULT_ALREADY_EXTRACTED_CONFIDENCE = 0.85
DEFAULT_SUPPORT_PAGE_TOP_N = 8
DEFAULT_RERANK_W_SEMANTIC = 0.65
DEFAULT_RERANK_W_TABLE = 0.15
DEFAULT_RERANK_W_LABEL = 0.20
MAX_LABEL_TERMS = 40
MAX_RETRIEVAL_QUERY_CHARS = 6000

LAYOUT_PREPARATION_SYSTEM_PROMPT = """
You prepare selected annual-report PDF page text for financial RAG indexing.
Your task is document-structure preparation only. Do not perform financial
metric extraction, calculations, interpretation, summarization or correction.

Return valid JSON only. The JSON object must contain a top-level "pages" array.
Include exactly one page object for every supplied PDF page. Each page object
must contain:
- "page_number": the exact integer page number supplied in the input.
- "chunks": an array of structural chunks for that page.

Each chunk object must contain:
- "chunk_type": "table" or "narrative".
- "section_heading": the exact heading, if present.
- "table_title": the exact table title, if present.
- "units": the exact stated units, if present.
- "continues_from_previous_page": a boolean.
- "continues_on_next_page": a boolean.
- "content": the content represented as Markdown.

Requirements:
- Never invent or change PDF page numbers.
- Keep every page associated with its supplied PDF page number.
- Separate distinct tables and narrative sections into separate chunks.
- Keep side-by-side tables separate.
- Preserve headings, subheadings, table titles, units, footnotes and note
  references.
- Preserve every table row, row order, column and reported value.
- Preserve reporting-year labels and the relationship between each value
  and its original row and column.
- Preserve hierarchical column headings and their complete column paths.
- Repeat complete column headers when splitting long tables between rows.
- Preserve table continuations on their original pages.
- Keep original narrative wording; do not paraphrase.
- Represent tables as Markdown tables, with one row per source row.
- Do not combine rows, remove repeated labels, calculate totals, change signs,
  convert units, normalize values or infer missing information.
- Do not invent headings, rows, values, units, periods or footnotes.
- If a page has no table, return narrative chunks.
- If a page has both tables and narrative text, preserve both.
- Include all source information. If layout is ambiguous, preserve the
  extracted text faithfully in a narrative chunk.
""".strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value or 0.0)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _normalize_name(value: Any) -> str:
    value = unicodedata.normalize("NFKC", str(value or ""))
    return " ".join(value.split()).casefold()


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _page_number(page: Dict[str, Any]) -> int:
    return _safe_int(page.get("page_number", page.get("page")), -1)


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        COMPANY_STATEMENT_RE.search(head)
        and not CONSOLIDATED_HINT_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone company statements when consolidated pages exist."""
    ordered_pages = sorted(pages, key=_page_number)
    has_consolidated = any(
        CONSOLIDATED_HINT_RE.search(_page_text(page)[:1500])
        for page in ordered_pages
    )

    if not has_consolidated:
        return [
            page for page in ordered_pages
            if not _is_company_statement_text(_page_text(page))
        ]

    filtered = []
    in_company_section = False

    for page in ordered_pages:
        text = _page_text(page)
        head = text[:1500]

        if CONSOLIDATED_HINT_RE.search(head):
            in_company_section = False
        elif COMPANY_SECTION_START_RE.search(head):
            in_company_section = True

        if not in_company_section and not _is_company_statement_text(text):
            filtered.append(page)

    return filtered


def _primary_statement_page_numbers(
    pages: List[Dict[str, Any]],
) -> set:
    primary_categories = {
        "income_statement",
        "balance_sheet",
        "cash_flow",
        "changes_in_equity",
    }
    page_numbers = set()

    for page in pages:
        number = _page_number(page)
        categories = page.get("categories") or []
        if isinstance(categories, str):
            categories = [item.strip() for item in categories.split(",")]
        category_match = bool(primary_categories.intersection(
            str(item).casefold() for item in categories
        ))
        heading_match = bool(
            PRIMARY_STATEMENT_RE.search(_page_text(page)[:2500])
        )
        if number >= 0 and (category_match or heading_match):
            page_numbers.add(number)

    return page_numbers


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


def _parse_layout_response(response: Any) -> Optional[Dict[str, Any]]:
    content = getattr(response, "content", response)

    if isinstance(content, list):
        content = "\n".join(
            item if isinstance(item, str) else str(item.get("text", ""))
            for item in content
            if isinstance(item, (str, dict))
        )

    content = str(content or "").strip()
    if not content:
        return None

    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        content,
        re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        content = fenced.group(1)

    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None

    try:
        payload = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        logger.warning("Layout preparation returned invalid JSON")
        return None

    return payload if isinstance(payload, dict) else None


def _numeric_fingerprints(text: str, page_number: int) -> set:
    fingerprints = set()
    for token in NUMBER_TOKEN_RE.findall(text or ""):
        negative = (
            (token.startswith("(") and token.endswith(")"))
            or token.startswith("-")
        )
        digits = re.sub(r"\D", "", token)
        if not digits or digits == str(page_number):
            continue
        fingerprints.add((digits.lstrip("0") or "0", negative))
    return fingerprints


def _chunk_content(chunk: Dict[str, Any], page_number: int) -> str:
    content = str(
        chunk.get("content")
        or chunk.get("markdown")
        or chunk.get("text")
        or ""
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

    categories = page.get("categories") or []
    category_text = (
        ",".join(map(str, categories))
        if isinstance(categories, list)
        else str(categories)
    )
    documents = []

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
        ",".join(map(str, categories))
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
        length = len(_page_text(page))
        if current and (
            len(current) >= batch_size
            or current_chars + length > max_input_chars
        ):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(page)
        current_chars += length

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
    coverage_threshold: float,
    errors: List[str],
) -> List[Document]:
    """Create structural chunks and validate numeric coverage per page."""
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
            {"page_number": _page_number(page), "text": _page_text(page)}
            for page in batch
        ]
        prompt = (
            f"Prepare these PDF pages into structural chunks. "
            f"Target chunk size: approximately {chunk_size} characters.\n"
            "Return one entry per supplied page. Do not merge page numbers.\n"
            f"INPUT PAGES:\n{json.dumps(page_inputs, ensure_ascii=False)}"
        )

        try:
            response = preparation_llm.invoke([
                SystemMessage(content=LAYOUT_PREPARATION_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            payload = _parse_layout_response(response)
        except Exception as exc:
            logger.exception("Layout preparation failed")
            errors.append(f"Layout preparation failed: {exc}")
            payload = None

        expected_numbers = {_page_number(page) for page in batch}
        page_results: Dict[int, Any] = {}
        duplicate_numbers = set()

        if payload:
            for result in payload.get("pages", []) or []:
                if not isinstance(result, dict):
                    continue
                number = _safe_int(result.get("page_number"), -1)
                if number not in expected_numbers:
                    errors.append(
                        f"Layout preparation returned unexpected page "
                        f"number {number}; ignoring that page result."
                    )
                    continue
                if number in page_results:
                    duplicate_numbers.add(number)
                page_results[number] = result.get("chunks", [])

            if not page_results and len(batch) == 1:
                page_results[_page_number(batch[0])] = (
                    payload.get("chunks", [])
                )

            for number in sorted(duplicate_numbers):
                errors.append(
                    f"Layout preparation returned duplicate results for "
                    f"page {number}; using the last result."
                )

            missing_numbers = expected_numbers - set(page_results)
            if missing_numbers:
                errors.append(
                    "Layout preparation omitted page(s): "
                    + ", ".join(map(str, sorted(missing_numbers)))
                    + "; using original page text."
                )

        for page in batch:
            page_number = _page_number(page)
            original_text = _page_text(page)
            documents = _structural_documents(
                page_number,
                page,
                page_results.get(page_number, []),
            )

            if documents:
                prepared_text = "\n".join(
                    document.page_content for document in documents
                )
                source_numbers = _numeric_fingerprints(
                    original_text, page_number
                )
                prepared_numbers = _numeric_fingerprints(
                    prepared_text, page_number
                )
                missing_numbers = source_numbers - prepared_numbers
                coverage = (
                    1 - len(missing_numbers) / len(source_numbers)
                    if source_numbers else 1.0
                )
                if coverage < coverage_threshold:
                    errors.append(
                        f"Page {page_number}: numeric coverage failed "
                        f"({coverage:.1%}); using original text."
                    )
                    documents = []

            if documents:
                prepared_docs.extend(documents)
            else:
                prepared_docs.extend(_fallback_page_documents(
                    page,
                    splitter,
                    chunk_size,
                    "LLM output unavailable or numeric coverage failed",
                ))

    return prepared_docs


def _additional_rule_sections(rules: Any) -> Tuple[str, str]:
    """Separate Include and Exclude sections when they are present."""
    text = str(rules or "").strip()
    heading_re = re.compile(
        r"(?im)^\s*(?:[-*]\s*)?(?:#{1,6}\s*)?(?:\*\*|__)?\s*"
        r"(include|exclude)\s*:?[ \t]*(?:\*\*|__)?\s*:?[ \t]*$"
    )
    headings = list(heading_re.finditer(text))
    if not headings:
        return text, ""

    sections = {"include": [], "exclude": []}
    for index, match in enumerate(headings):
        next_start = (
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(text)
        )
        section_text = text[match.end():next_start].strip()
        sections[match.group(1).casefold()].append(section_text)

    return (
        "\n".join(sections["include"]).strip(),
        "\n".join(sections["exclude"]).strip(),
    )


def _label_terms(
    variable: str,
    description: str = "",
    formula: str = "",
    remarks: str = "",
    additional_rules: str = "",
    candidate_docs: Optional[List[Document]] = None,
) -> List[str]:
    include_rules, _ = _additional_rule_sections(additional_rules)
    source = " ".join((
        variable,
        description,
        formula,
        remarks,
        include_rules,
    ))
    terms = list(dict.fromkeys(re.findall(
        r"[a-z][a-z0-9&'/-]{3,}",
        _normalize_text(source),
    )))

    if not candidate_docs or len(candidate_docs) < 3:
        return terms[:MAX_LABEL_TERMS]

    document_frequency: Dict[str, int] = {}
    for document in candidate_docs:
        document_terms = set(re.findall(
            r"[a-z][a-z0-9&'/-]{3,}",
            _normalize_text(document.page_content),
        ))
        for term in document_terms:
            document_frequency[term] = document_frequency.get(term, 0) + 1

    common_term_limit = math.ceil(len(candidate_docs) * 0.75)
    distinctive_terms = [
        term for term in terms
        if document_frequency.get(term, 0) <= common_term_limit
    ]
    return (distinctive_terms or terms)[:MAX_LABEL_TERMS]


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    include_rules, _ = _additional_rule_sections(
        metric.get("additional_rules")
    )
    parts = [
        str(metric.get("variable") or "").replace("_", " "),
        str(metric.get("worksheet") or "").replace("_", " "),
        str(metric.get("description") or ""),
        f"Formula: {metric.get('formula') or ''}",
        f"Remarks: {metric.get('remarks') or ''}",
        f"Eligible items to identify: {include_rules}",
    ]
    query = " ".join(part for part in parts if part.strip())
    return query[:MAX_RETRIEVAL_QUERY_CHARS]


def _table_structure_score(text: str) -> float:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return 0.0

    numeric_lines = sum(bool(NUMBER_RE.search(line)) for line in lines)
    multi_number_lines = sum(
        len(NUMBER_RE.findall(line)) >= 2 for line in lines
    )
    years = len(YEAR_RE.findall(text))
    units = float(bool(UNIT_RE.search(text)))
    headers = float(bool(TABLE_HINT_RE.search(text)))
    score = (
        0.35 * min(numeric_lines / len(lines) / 0.25, 1.0)
        + 0.25 * min(multi_number_lines / len(lines) / 0.15, 1.0)
        + 0.20 * min(years / 3, 1.0)
        + 0.10 * units
        + 0.10 * headers
    )
    return min(score, 1.0)


def _label_match_score(text: str, labels: List[str]) -> float:
    if not labels:
        return 0.0
    normalized = _normalize_text(text)
    hits = sum(label in normalized for label in labels)
    return hits / len(labels)


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    from sentence_transformers import CrossEncoder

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
        scores = model.predict([
            (query, document.page_content) for document in docs
        ])
        return [float(score) for score in scores]
    except Exception:
        logger.exception("Financial cross-encoder reranking failed")
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-9:
        return [0.5] * len(values)
    return [(value - low) / (high - low) for value in values]


def rerank_financial_chunks(
    docs: List[Document],
    query: str,
    *,
    variable: str,
    description: str,
    formula: str,
    remarks: str,
    additional_rules: str,
    model_name: str,
    top_n: int,
    w_semantic: float = DEFAULT_RERANK_W_SEMANTIC,
    w_table: float = DEFAULT_RERANK_W_TABLE,
    w_label: float = DEFAULT_RERANK_W_LABEL,
    use_semantic: bool = True,
) -> List[Document]:
    docs = [
        document for document in docs
        if not _is_company_statement_text(document.page_content)
    ]
    if not docs:
        return []

    labels = _label_terms(
        variable,
        description,
        formula,
        remarks,
        additional_rules,
        docs,
    )
    semantic_scores = (
        _cross_encoder_scores(docs, query, model_name)
        if use_semantic and w_semantic > 0
        else [0.0] * len(docs)
    )
    semantic = _minmax(semantic_scores)
    scored = []

    for index, document in enumerate(docs):
        table_score = _table_structure_score(document.page_content)
        if (document.metadata or {}).get("is_structured"):
            table_score = max(table_score, 0.65)
        label_score = _label_match_score(document.page_content, labels)
        score = (
            (w_semantic * semantic[index] if use_semantic else 0.0)
            + w_table * table_score
            + w_label * label_score
        )
        page_number = _safe_int(
            (document.metadata or {}).get("page_number"),
            0,
        )
        scored.append((score, page_number, document))

    scored.sort(key=lambda item: (
        -round(item[0], 4),
        item[1],
        item[2].page_content,
    ))
    return [document for _, _, document in scored[:max(top_n, 1)]]


def _documents_to_lcel_chunks(
    documents: List[Document],
) -> List[Dict[str, Any]]:
    chunks = []
    for document in documents:
        chunks.append({
            "text": document.page_content,
            "metadata": json.dumps(
                document.metadata or {},
                ensure_ascii=False,
                default=str,
            ),
        })
    return chunks


def _lcel_chunks_to_documents(
    chunks: List[Dict[str, Any]],
) -> List[Document]:
    documents = []
    for chunk in chunks or []:
        if not isinstance(chunk, dict):
            continue
        metadata = chunk.get("metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        documents.append(Document(
            page_content=str(chunk.get("text") or ""),
            metadata=metadata if isinstance(metadata, dict) else {},
        ))
    return documents


def _build_collection_name() -> str:
    return f"rag_recovery_{uuid4().hex[:20]}"


def _build_index_chain(
    collection_name: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
):
    chunk_step = RunnableLambda(base_chunker).bind(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        remove_duplicates=True,
    )
    index_step = RunnableLambda(index_chunks_llama).bind(
        embedding_model_name=embedding_model,
        sentence_window_retrieval=False,
    )
    return (
        RunnablePassthrough.assign(
            chunks=RunnableLambda(lambda value: value["documents"])
            | chunk_step
        )
        | RunnableLambda(lambda value: {
            "collection_name": collection_name,
            "chunks": value["chunks"],
        })
        | index_step
    )


def _rerank_chunk_payload(
    payload: Dict[str, Any],
    metric: Dict[str, Any],
    settings: Any,
    top_n: int,
    excluded_page_numbers: Optional[set] = None,
) -> List[Dict[str, Any]]:
    docs = _lcel_chunks_to_documents(payload.get("retrieved_chunks", []))
    excluded = excluded_page_numbers or set()
    docs = [
        document for document in docs
        if _safe_int(
            (document.metadata or {}).get("page_number"), -1
        ) not in excluded
    ]
    enabled = bool(getattr(settings, "rag_rerank_enabled", True))
    reranked = rerank_financial_chunks(
        docs,
        str(payload.get("question") or _build_retrieval_query(metric)),
        variable=str(metric.get("variable") or ""),
        description=str(metric.get("description") or ""),
        formula=str(metric.get("formula") or ""),
        remarks=str(metric.get("remarks") or ""),
        additional_rules=str(metric.get("additional_rules") or ""),
        model_name=str(getattr(settings, "rag_rerank_model", "")),
        top_n=top_n,
        w_semantic=(
            _safe_float(
                getattr(settings, "rag_rerank_w_semantic", DEFAULT_RERANK_W_SEMANTIC),
                DEFAULT_RERANK_W_SEMANTIC,
            ) if enabled else 0.0
        ),
        w_table=_safe_float(
            getattr(settings, "rag_rerank_w_table", DEFAULT_RERANK_W_TABLE),
            DEFAULT_RERANK_W_TABLE,
        ),
        w_label=_safe_float(
            getattr(settings, "rag_rerank_w_label", DEFAULT_RERANK_W_LABEL),
            DEFAULT_RERANK_W_LABEL,
        ),
        use_semantic=enabled,
    )
    return _documents_to_lcel_chunks(reranked)


def _build_retrieval_chain(
    embedding_model: str,
    similarity_top_k: int,
    metric: Dict[str, Any],
    settings: Any,
    rerank_top_n: int,
    primary_page_numbers: Optional[set] = None,
):
    retrieval_step = RunnablePassthrough.assign(
        retrieved_chunks=RunnableLambda(
            retrieve_from_llama_store
        ).bind(
            embedding_model_name=embedding_model,
            similarity_top_k=similarity_top_k,
            hybrid_search_args=None,
        )
    )
    rerank_step = RunnablePassthrough.assign(
        retrieved_chunks=RunnableLambda(
            lambda value: _rerank_chunk_payload(
                value,
                metric,
                settings,
                rerank_top_n,
                primary_page_numbers,
            )
        )
    )
    context_step = RunnablePassthrough.assign(
        context=RunnableLambda(create_context_from_chunks)
    )
    return retrieval_step | rerank_step | context_step


def _build_llm(settings: Any):
    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )
    try:
        return llm.bind(temperature=0.0, seed=42)
    except Exception:
        return llm.bind(temperature=0.0)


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


def _prepare_primary_documents(
    selected_pages: List[Dict[str, Any]],
    prepared_docs: List[Document],
) -> List[Document]:
    primary_pages = _primary_statement_page_numbers(selected_pages)
    primary_docs = []
    for document in prepared_docs:
        page_number = _safe_int(
            (document.metadata or {}).get("page_number"), -1
        )
        if page_number not in primary_pages:
            continue
        metadata = dict(document.metadata or {})
        metadata["is_primary"] = True
        primary_docs.append(Document(
            page_content=document.page_content,
            metadata=metadata,
        ))
    return primary_docs


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
    minimum_confidence: float = DEFAULT_ALREADY_EXTRACTED_CONFIDENCE,
) -> str:
    lines = []
    worksheet_key = _normalize_name(worksheet)
    for year, items in answers_by_year.items():
        entries = []
        for item in items:
            if (
                _normalize_name(item.get("worksheet")) != worksheet_key
                or item.get("answer") in (None, "", "N/A")
                or _safe_float(item.get("confidence")) < minimum_confidence
            ):
                continue
            entries.append(
                f"{item.get('variable')}={item.get('answer')}"
            )
        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))
    return "\n".join(lines)


def _format_source_fields(raw_fields: Any, answer: str) -> List[str]:
    fields = [
        str(field).strip()
        for field in (raw_fields or [])
        if str(field).strip()
    ]
    if not fields:
        return []

    formatted = []
    for field in fields:
        has_value = any(
            separator in field for separator in ("–", "—", " - ")
        )
        if has_value and re.search(r"\d", field):
            formatted.append(field)
        elif (
            answer
            and answer.upper() not in {"N/A", "NA", "NONE"}
            and len(fields) == 1
        ):
            formatted.append(f"{field} – {answer}")
        else:
            formatted.append(field)
    return formatted


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    variable = getattr(match, "variable", None)
    worksheet = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)
    if year is None:
        year = years[0] if years else None
    if year not in answers_by_year:
        return
    if _normalize_name(variable) != _normalize_name(metric.get("variable")):
        return
    if _normalize_name(worksheet) != _normalize_name(metric.get("worksheet")):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )
    if str(answer).upper() in {"N/A", "NA", "", "NONE"}:
        return

    page_number = _safe_int(getattr(match, "page_number", -1), -1)
    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable")) == _normalize_name(variable)
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(worksheet)
            and item.get("answer") == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": _safe_float(
                    getattr(match, "confidence", 0.0)
                ),
                "source_fields": _format_source_fields(
                    getattr(match, "source_fields", None), str(answer)
                ),
                "source_heading": getattr(match, "source_heading", None),
                "source_text": getattr(match, "source_text", None) or "",
                "page_number": page_number,
                "formula": metric.get("formula"),
                "source_link": build_hyperlink(page_number, source_link),
                "rag_extracted": "Yes",
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            (document.metadata or {}).get("page_number"), -1
                        ),
                        "content": document.page_content,
                    }
                    for document in retrieved_docs
                ],
            })
            break


def _missing_years(
    metric: Dict[str, Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> List[Any]:
    missing = []
    worksheet = _normalize_name(metric.get("worksheet"))
    variable = _normalize_name(metric.get("variable"))
    for year, items in answers_by_year.items():
        match = next((
            item for item in items
            if (
                _normalize_name(item.get("worksheet")) == worksheet
                and _normalize_name(item.get("variable")) == variable
            )
        ), None)
        if match is None or str(
            match.get("answer") or ""
        ).upper() in {"", "N/A", "NA", "NONE"}:
            missing.append(year)
    return missing


def _find_metric_supporting_docs(
    metric: Dict[str, Any],
    prepared_docs: List[Document],
    primary_page_numbers: set,
    settings: Any,
    top_n: int,
) -> Tuple[List[Document], List[int]]:
    """Rank non-primary pages using the selected metric's own details."""
    docs_by_page: Dict[int, List[Document]] = {}
    for document in prepared_docs:
        page_number = _safe_int(
            (document.metadata or {}).get("page_number"), -1
        )
        if page_number < 0 or page_number in primary_page_numbers:
            continue
        docs_by_page.setdefault(page_number, []).append(document)

    if not docs_by_page:
        return [], []

    page_candidates = []
    for page_number, page_docs in docs_by_page.items():
        page_text = "\n\n".join(
            document.page_content for document in page_docs
        )
        if _is_company_statement_text(page_text):
            continue
        page_candidates.append(Document(
            page_content=page_text,
            metadata={
                "page_number": page_number,
                "is_structured": any(
                    bool((document.metadata or {}).get("is_structured"))
                    for document in page_docs
                ),
            },
        ))

    if not page_candidates:
        return [], []

    enabled = bool(getattr(settings, "rag_rerank_enabled", True))
    ranked_pages = rerank_financial_chunks(
        page_candidates,
        _build_retrieval_query(metric),
        variable=str(metric.get("variable") or ""),
        description=str(metric.get("description") or ""),
        formula=str(metric.get("formula") or ""),
        remarks=str(metric.get("remarks") or ""),
        additional_rules=str(metric.get("additional_rules") or ""),
        model_name=str(getattr(settings, "rag_rerank_model", "")),
        top_n=min(max(top_n, 1), len(page_candidates)),
        w_semantic=(
            _safe_float(
                getattr(settings, "rag_rerank_w_semantic", DEFAULT_RERANK_W_SEMANTIC),
                DEFAULT_RERANK_W_SEMANTIC,
            ) if enabled else 0.0
        ),
        w_table=_safe_float(
            getattr(settings, "rag_rerank_w_table", DEFAULT_RERANK_W_TABLE),
            DEFAULT_RERANK_W_TABLE,
        ),
        w_label=_safe_float(
            getattr(settings, "rag_rerank_w_label", DEFAULT_RERANK_W_LABEL),
            DEFAULT_RERANK_W_LABEL,
        ),
        use_semantic=enabled,
    )
    selected_page_numbers = sorted({
        _safe_int((document.metadata or {}).get("page_number"), -1)
        for document in ranked_pages
        if _safe_int((document.metadata or {}).get("page_number"), -1) >= 0
    })
    selected_page_set = set(selected_page_numbers)
    supporting_docs = [
        document for document in prepared_docs
        if _safe_int(
            (document.metadata or {}).get("page_number"), -1
        ) in selected_page_set
    ]
    return supporting_docs, selected_page_numbers


def _run_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    excel_data: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    prepared_docs: List[Document],
    primary_docs: List[Document],
    primary_page_numbers: set,
    collection_name: str,
    settings: Any,
    structured_llm: Any,
    source_link: str,
    retrieve_top_k: int,
    rerank_top_n: int,
    support_page_top_n: int,
    errors: List[str],
    support_pages_by_metric: Dict[str, List[int]],
    retry_years: Optional[Dict[Tuple[str, str], List[Any]]] = None,
) -> None:
    for metric in metrics:
        variable = str(metric.get("variable") or "")
        worksheet = str(metric.get("worksheet") or "")
        metric_key = (worksheet, variable)
        metric_years = (
            retry_years.get(metric_key, years)
            if retry_years is not None
            else years
        )
        query = _build_retrieval_query(metric)

        try:
            supporting_docs, supporting_page_numbers = (
                _find_metric_supporting_docs(
                    metric=metric,
                    prepared_docs=prepared_docs,
                    primary_page_numbers=primary_page_numbers,
                    settings=settings,
                    top_n=support_page_top_n,
                )
            )
            support_pages_by_metric[variable] = supporting_page_numbers

            retrieval_chain = _build_retrieval_chain(
                embedding_model=str(settings.rag_embedding_model),
                similarity_top_k=retrieve_top_k,
                metric=metric,
                settings=settings,
                rerank_top_n=rerank_top_n,
                primary_page_numbers=primary_page_numbers,
            )
            result = retrieval_chain.invoke({
                "question": query,
                "collection_name": collection_name,
            })
            retrieved_chunks = result.get("retrieved_chunks", [])
            retrieved_docs = _lcel_chunks_to_documents(retrieved_chunks)
            retrieved_page_numbers = {
                _safe_int(
                    (document.metadata or {}).get("page_number"), -1
                )
                for document in retrieved_docs
            }

            additional_support_docs = []
            seen = set()
            for document in supporting_docs:
                page_number = _safe_int(
                    (document.metadata or {}).get("page_number"), -1
                )
                key = (page_number, document.page_content)
                if (
                    page_number in primary_page_numbers
                    or page_number in retrieved_page_numbers
                    or key in seen
                ):
                    continue
                additional_support_docs.append(document)
                seen.add(key)

            primary_context = "\n\n".join(
                _context_for_document(document)
                for document in primary_docs
            )
            supporting_context = "\n\n".join(
                _context_for_document(document)
                for document in additional_support_docs
            )
            retrieved_context = str(result.get("context") or "")
            context = "\n\n".join(
                part for part in (
                    primary_context,
                    supporting_context,
                    retrieved_context,
                ) if part
            )

            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
                minimum_confidence=_safe_float(
                    getattr(
                        settings,
                        "rag_already_extracted_min_confidence",
                        DEFAULT_ALREADY_EXTRACTED_CONFIDENCE,
                    ),
                    DEFAULT_ALREADY_EXTRACTED_CONFIDENCE,
                ),
            )
            prompt = build_rag_recovery_user_prompt(
                user_prompt=get_user_prompt([metric]),
                years=metric_years,
                context=context,
                excel_data=excel_data,
                worksheet=worksheet,
                already_extracted=already_extracted,
                metric=metric,
            )
            response: MultiYearExtractionResponse = structured_llm.invoke([
                ("system", RAG_RECOVERY_SYSTEM_PROMPT),
                ("human", prompt),
            ])
            errors.extend(response.errors or [])

            trace_docs = list(primary_docs) + list(retrieved_docs)
            trace_docs.extend(additional_support_docs)
            for match in response.answers or []:
                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=metric_years,
                    retrieved_docs=trace_docs,
                    source_link=source_link,
                )
        except Exception as exc:
            logger.exception("RAG extraction failed for metric %s", variable)
            errors.append(f"rag_recovery metric '{variable}' error: {exc}")


def rag_recovery(state: FinancialGraphState) -> dict:
    """Recover multiple financial metrics using layout-aware Custom LCEL RAG."""
    settings = get_settings()
    errors = list(state.get("errors", []) or [])
    template_data = list(state.get("excel_data", []) or [])

    if TEST_WORKSHEET:
        template_data = [
            item for item in template_data
            if item.get("worksheet") == TEST_WORKSHEET
        ]

    excel_data = [
        item for item in template_data
        if item.get("variable")
        and str(item.get("variable")).strip().casefold()
        not in {"table_name", "table_description"}
    ]
    raw_selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=_page_number,
    )
    selected_pages = _filter_consolidated_pages(raw_selected_pages)

    if not selected_pages:
        empty = [_empty_answer(metric) for metric in excel_data]
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "rag_recovery skipped: no selected_pages"
            ],
            "use_rag": False,
        }

    primary_page_numbers = _primary_statement_page_numbers(selected_pages)
    primary_year_pages = [
        page for page in selected_pages
        if _page_number(page) in primary_page_numbers
    ]
    years = detect_years(primary_year_pages or selected_pages) or [None]
    answers_by_year = {
        year: [_empty_answer(metric) for metric in excel_data]
        for year in years
    }
    metrics = sorted(
        excel_data,
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
            str(metric.get("variable") or ""),
        ),
    )

    if not metrics:
        answers = answers_by_year.get(years[0], [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    chunk_size = max(
        _safe_int(
            getattr(settings, "rag_chunk_size", DEFAULT_CHUNK_SIZE),
            DEFAULT_CHUNK_SIZE,
        ),
        1,
    )
    chunk_overlap = min(
        max(_safe_int(
            getattr(settings, "rag_chunk_overlap", DEFAULT_CHUNK_OVERLAP),
            DEFAULT_CHUNK_OVERLAP,
        ), 0),
        chunk_size - 1,
    )
    top_k = max(
        _safe_int(
            getattr(settings, "rag_similarity_top_k", DEFAULT_SIMILARITY_TOP_K),
            DEFAULT_SIMILARITY_TOP_K,
        ),
        1,
    )
    rerank_top_n = max(
        _safe_int(
            getattr(settings, "rag_rerank_top_n", DEFAULT_RERANK_TOP_N),
            DEFAULT_RERANK_TOP_N,
        ),
        1,
    )
    retrieve_multiplier = max(
        _safe_int(
            getattr(
                settings,
                "rag_retrieve_multiplier",
                DEFAULT_RETRIEVE_MULTIPLIER,
            ),
            DEFAULT_RETRIEVE_MULTIPLIER,
        ),
        1,
    )
    retrieve_top_k = max(top_k * retrieve_multiplier, 1)
    layout_batch_size = max(
        _safe_int(
            getattr(
                settings,
                "rag_layout_batch_size",
                DEFAULT_LAYOUT_BATCH_SIZE,
            ),
            DEFAULT_LAYOUT_BATCH_SIZE,
        ),
        1,
    )
    layout_max_input_chars = max(
        _safe_int(
            getattr(
                settings,
                "rag_layout_max_input_chars",
                DEFAULT_LAYOUT_MAX_INPUT_CHARS,
            ),
            DEFAULT_LAYOUT_MAX_INPUT_CHARS,
        ),
        chunk_size,
    )
    numeric_coverage_threshold = min(max(_safe_float(
        getattr(
            settings,
            "rag_numeric_coverage_threshold",
            DEFAULT_NUMERIC_COVERAGE_THRESHOLD,
        ),
        DEFAULT_NUMERIC_COVERAGE_THRESHOLD,
    ), 0.0), 1.0)
    support_page_top_n = max(
        _safe_int(
            getattr(
                settings,
                "rag_support_page_top_n",
                DEFAULT_SUPPORT_PAGE_TOP_N,
            ),
            DEFAULT_SUPPORT_PAGE_TOP_N,
        ),
        1,
    )

    source_link = (
        str(getattr(settings, "sharepoint_link", "") or "")
        + str(state.get("pdf_file_name", "")).replace(" ", "%20")
    )
    collection_name = _build_collection_name()

    try:
        llm = _build_llm(settings)
        prepared_docs = _prepare_layout_aware_chunks(
            selected_pages=selected_pages,
            preparation_llm=llm,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=layout_batch_size,
            max_input_chars=layout_max_input_chars,
            coverage_threshold=numeric_coverage_threshold,
            errors=errors,
        )
        if not prepared_docs:
            raise ValueError("No usable report chunks were prepared.")

        index_documents = _documents_to_lcel_chunks(prepared_docs)
        index_chain = _build_index_chain(
            collection_name=collection_name,
            embedding_model=str(settings.rag_embedding_model),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        index_chain.invoke({"documents": index_documents})

        primary_docs = _prepare_primary_documents(
            selected_pages,
            prepared_docs,
        )
        structured_llm = (
            llm.with_structured_output(MultiYearExtractionResponse)
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )
    except Exception as exc:
        logger.exception("RAG indexing or chain initialization failed")
        return {
            "original_answers": [
                _empty_answer(metric) for metric in excel_data
            ],
            "answers": [
                _empty_answer(metric) for metric in excel_data
            ],
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors + [
                f"Failed to prepare or index report pages: {exc}"
            ],
            "use_rag": False,
        }

    support_pages_by_metric: Dict[str, List[int]] = {}
    _run_metric_pass(
        metrics=metrics,
        excel_data=excel_data,
        years=years,
        answers_by_year=answers_by_year,
        prepared_docs=prepared_docs,
        primary_docs=primary_docs,
        primary_page_numbers=primary_page_numbers,
        collection_name=collection_name,
        settings=settings,
        structured_llm=structured_llm,
        source_link=source_link,
        retrieve_top_k=retrieve_top_k,
        rerank_top_n=rerank_top_n,
        support_page_top_n=support_page_top_n,
        errors=errors,
        support_pages_by_metric=support_pages_by_metric,
    )

    retry_metrics = []
    retry_years = {}
    for metric in metrics:
        missing = _missing_years(metric, answers_by_year)
        if missing:
            retry_metrics.append(metric)
            retry_years[
                (
                    str(metric.get("worksheet") or ""),
                    str(metric.get("variable") or ""),
                )
            ] = missing

    if retry_metrics:
        _run_metric_pass(
            metrics=retry_metrics,
            excel_data=excel_data,
            years=years,
            answers_by_year=answers_by_year,
            prepared_docs=prepared_docs,
            primary_docs=primary_docs,
            primary_page_numbers=primary_page_numbers,
            collection_name=collection_name,
            settings=settings,
            structured_llm=structured_llm,
            source_link=source_link,
            retrieve_top_k=retrieve_top_k * 2,
            rerank_top_n=rerank_top_n + 4,
            support_page_top_n=support_page_top_n + 4,
            errors=errors,
            support_pages_by_metric=support_pages_by_metric,
            retry_years=retry_years,
        )

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])
    prepared_page_numbers = sorted({
        _safe_int((document.metadata or {}).get("page_number"), -1)
        for document in prepared_docs
        if _safe_int((document.metadata or {}).get("page_number"), -1) >= 0
    })

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": collection_name,
        "input_page_count": len(raw_selected_pages),
        "pages_after_consolidated_filter": len(selected_pages),
        "prepared_page_count": len(prepared_page_numbers),
        "prepared_page_numbers": prepared_page_numbers,
        "primary_pages_included": sorted(primary_page_numbers),
        "supporting_pages_by_metric": support_pages_by_metric,
    }

```


### RAG_RECOVERY_INTERACTIVE
```python
"""RAG recovery for financial spreading extraction."""

import json
import logging
import math
import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.llm import create_llm
from custom_lcel_components.retrieval import retrieve_from_llama_store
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
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(
    r"(?<![\w])(?:\()?-?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?(?:\))?"
)
NUMBER_TOKEN_RE = re.compile(
    r"(?<!\w)(?:\(?-?\d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?\)?|"
    r"[+-]?\d{3,}(?:\.\d+)?%?)(?!\w)"
)
COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
COMPANY_SECTION_START_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|"
    r"comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)
CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)
PRIMARY_STATEMENT_RE = re.compile(
    r"\bconsolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|"
    r"balance\s+sheets?)\b",
    re.IGNORECASE,
)
TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:consolidated\s+(?:statement|balance\s+sheet|"
    r"income|profit|cash\s*flow)|statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements)",
    re.IGNORECASE,
)
UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?)\b",
    re.IGNORECASE,
)

DEFAULT_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_SIMILARITY_TOP_K = 10
DEFAULT_RERANK_TOP_N = 8
DEFAULT_RETRIEVE_MULTIPLIER = 1
DEFAULT_LAYOUT_BATCH_SIZE = 2
DEFAULT_LAYOUT_MAX_INPUT_CHARS = 12000
DEFAULT_NUMERIC_COVERAGE_THRESHOLD = 0.98
DEFAULT_ALREADY_EXTRACTED_CONFIDENCE = 0.85
DEFAULT_SUPPORT_PAGE_TOP_N = 8
MAX_LABEL_TERMS = 40
MAX_RETRIEVAL_QUERY_CHARS = 6000

LAYOUT_PREPARATION_SYSTEM_PROMPT = """
You prepare selected annual-report PDF page text for financial RAG indexing.
Your task is document-structure preparation only. Do not perform financial
metric extraction, calculations, interpretation, summarization or correction.

Return valid JSON only. The JSON object must contain a top-level "pages" array.
Include exactly one page object for every supplied PDF page. Each page object
must contain:
- "page_number": the exact integer page number supplied in the input.
- "chunks": an array of structural chunks for that page.

Each chunk object must contain:
- "chunk_type": "table" or "narrative".
- "section_heading": the exact heading, if present.
- "table_title": the exact table title, if present.
- "units": the exact stated units, if present.
- "continues_from_previous_page": a boolean.
- "continues_on_next_page": a boolean.
- "content": the content represented as Markdown.

Requirements:
- Never invent or change PDF page numbers.
- Keep every page associated with its supplied PDF page number.
- Separate distinct tables and narrative sections into separate chunks.
- Keep side-by-side tables separate.
- Preserve headings, subheadings, table titles, units, footnotes and note
  references.
- Preserve every table row, row order, column and reported value.
- Preserve reporting-year labels and the relationship between each value
  and its original row and column.
- Preserve hierarchical column headings and their complete column paths.
- Repeat complete column headers when splitting long tables between rows.
- Preserve table continuations on their original pages.
- Keep original narrative wording; do not paraphrase.
- Represent tables as Markdown tables, with one row per source row.
- Do not combine rows, remove repeated labels, calculate totals, change signs,
  convert units, normalize values or infer missing information.
- Do not invent headings, rows, values, units, periods or footnotes.
- If a page has no table, return narrative chunks.
- If a page has both tables and narrative text, preserve both.
- Include all source information. If layout is ambiguous, preserve the
  extracted text faithfully in a narrative chunk.
""".strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value or 0.0)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _normalize_name(value: Any) -> str:
    value = unicodedata.normalize("NFKC", str(value or ""))
    return " ".join(value.split()).casefold()


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _page_number(page: Dict[str, Any]) -> int:
    return _safe_int(
        page.get("page_number", page.get("page")),
        -1,
    )


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        COMPANY_STATEMENT_RE.search(head)
        and not CONSOLIDATED_HINT_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone company statements when consolidated pages exist."""
    ordered_pages = sorted(pages, key=_page_number)
    has_consolidated = any(
        CONSOLIDATED_HINT_RE.search(_page_text(page)[:1500])
        for page in ordered_pages
    )

    if not has_consolidated:
        return [
            page for page in ordered_pages
            if not _is_company_statement_text(_page_text(page))
        ]

    filtered = []
    in_company_section = False

    for page in ordered_pages:
        text = _page_text(page)
        head = text[:1500]

        if CONSOLIDATED_HINT_RE.search(head):
            in_company_section = False
        elif COMPANY_SECTION_START_RE.search(head):
            in_company_section = True

        if not in_company_section and not _is_company_statement_text(text):
            filtered.append(page)

    return filtered


def _primary_statement_page_numbers(
    pages: List[Dict[str, Any]],
) -> set:
    return {
        _page_number(page)
        for page in pages
        if (
            _page_number(page) >= 0
            and PRIMARY_STATEMENT_RE.search(_page_text(page)[:2500])
        )
    }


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


def _parse_layout_response(response: Any) -> Optional[Dict[str, Any]]:
    content = getattr(response, "content", response)

    if isinstance(content, list):
        content = "\n".join(
            item if isinstance(item, str) else str(item.get("text", ""))
            for item in content
            if isinstance(item, (str, dict))
        )

    content = str(content or "").strip()
    if not content:
        return None

    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        content,
        re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        content = fenced.group(1)

    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None

    try:
        payload = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        logger.warning("Layout preparation returned invalid JSON")
        return None

    return payload if isinstance(payload, dict) else None


def _numeric_fingerprints(text: str, page_number: int) -> set:
    fingerprints = set()

    for token in NUMBER_TOKEN_RE.findall(text or ""):
        negative = (
            (token.startswith("(") and token.endswith(")"))
            or token.startswith("-")
        )
        digits = re.sub(r"\D", "", token)

        if not digits or digits == str(page_number):
            continue

        fingerprints.add((digits.lstrip("0") or "0", negative))

    return fingerprints


def _chunk_content(chunk: Dict[str, Any], page_number: int) -> str:
    content = str(
        chunk.get("content")
        or chunk.get("markdown")
        or chunk.get("text")
        or ""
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

    categories = page.get("categories") or []
    category_text = (
        ",".join(map(str, categories))
        if isinstance(categories, list)
        else str(categories)
    )

    documents = []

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

        documents.append(
            Document(page_content=content, metadata=metadata)
        )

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
        ",".join(map(str, categories))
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
        length = len(_page_text(page))

        if current and (
            len(current) >= batch_size
            or current_chars + length > max_input_chars
        ):
            batches.append(current)
            current = []
            current_chars = 0

        current.append(page)
        current_chars += length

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
    """Create structural chunks and validate numeric coverage per PDF page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    prepared_docs = []
    coverage_threshold = DEFAULT_NUMERIC_COVERAGE_THRESHOLD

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
            f"Prepare these PDF pages into structural chunks. "
            f"Target chunk size: approximately {chunk_size} characters.\n"
            "Return one entry per supplied page. Do not merge page numbers.\n"
            f"INPUT PAGES:\n{json.dumps(page_inputs, ensure_ascii=False)}"
        )

        try:
            response = preparation_llm.invoke([
                SystemMessage(content=LAYOUT_PREPARATION_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            payload = _parse_layout_response(response)
        except Exception as exc:
            logger.exception("Layout preparation failed")
            errors.append(f"Layout preparation failed: {exc}")
            payload = None

        page_results = {}
        expected_page_numbers = {_page_number(page) for page in batch}

        if payload:
            for result in payload.get("pages", []) or []:
                if not isinstance(result, dict):
                    continue

                number = _safe_int(result.get("page_number"), -1)
                if number not in expected_page_numbers:
                    errors.append(
                        f"Layout preparation returned unexpected page "
                        f"number {number}; ignoring that page result."
                    )
                    continue
                page_results[number] = result.get("chunks", [])

            if not page_results and len(batch) == 1:
                page_results[_page_number(batch[0])] = (
                    payload.get("chunks", [])
                )

            missing_page_numbers = expected_page_numbers - set(page_results)
            if missing_page_numbers:
                errors.append(
                    "Layout preparation omitted page(s): "
                    + ", ".join(map(str, sorted(missing_page_numbers)))
                    + "; using original page text."
                )

        for page in batch:
            page_number = _page_number(page)
            original_text = _page_text(page)

            documents = _structural_documents(
                page_number,
                page,
                page_results.get(page_number, []),
            )

            if documents:
                prepared_text = "\n".join(
                    document.page_content for document in documents
                )
                source_numbers = _numeric_fingerprints(
                    original_text, page_number
                )
                prepared_numbers = _numeric_fingerprints(
                    prepared_text, page_number
                )
                missing = source_numbers - prepared_numbers
                coverage = (
                    1 - len(missing) / len(source_numbers)
                    if source_numbers else 1.0
                )

                if coverage < coverage_threshold:
                    errors.append(
                        f"Page {page_number}: numeric coverage "
                        f"failed ({coverage:.1%}); using original text"
                    )
                    documents = []

            if documents:
                prepared_docs.extend(documents)
            else:
                prepared_docs.extend(
                    _fallback_page_documents(
                        page,
                        splitter,
                        chunk_size,
                        "LLM output unavailable or numeric coverage failed",
                    )
                )

    return prepared_docs


def _additional_rule_sections(rules: Any) -> Tuple[str, str]:
    """Return Include and Exclude rule text from a template rule field."""
    text = str(rules or "").strip()
    heading_re = re.compile(
        r"(?im)^\s*(?:[-*]\s*)?(?:\*\*|__)?\s*"
        r"(include|exclude)\s*:?[ \t]*(?:\*\*|__)?\s*:?[ \t]*"
    )
    headings = list(heading_re.finditer(text))

    if not headings:
        return text, ""

    sections = {"include": [], "exclude": []}
    for index, match in enumerate(headings):
        next_start = (
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(text)
        )
        section_text = text[match.end():next_start].strip()
        sections[match.group(1).casefold()].append(section_text)

    include_text = "\n".join(sections["include"]).strip()
    exclude_text = "\n".join(sections["exclude"]).strip()
    return include_text, exclude_text


def _label_terms(
    variable: str,
    description: str = "",
    formula: str = "",
    remarks: str = "",
    additional_rules: str = "",
    candidate_docs: Optional[List[Document]] = None,
) -> List[str]:
    include_rules, _ = _additional_rule_sections(additional_rules)
    source = " ".join((
        variable,
        description,
        formula,
        remarks,
        include_rules,
    ))
    terms = list(dict.fromkeys(re.findall(
        r"[a-z][a-z0-9&'/-]{3,}",
        _normalize_text(source),
    )))

    if not candidate_docs or len(candidate_docs) < 3:
        return terms[:MAX_LABEL_TERMS]

    document_frequency: Dict[str, int] = {}
    for document in candidate_docs:
        document_terms = set(re.findall(
            r"[a-z][a-z0-9&'/-]{3,}",
            _normalize_text(document.page_content),
        ))
        for term in document_terms:
            document_frequency[term] = document_frequency.get(term, 0) + 1

    common_term_limit = math.ceil(len(candidate_docs) * 0.75)
    distinctive_terms = [
        term for term in terms
        if document_frequency.get(term, 0) <= common_term_limit
    ]
    return (distinctive_terms or terms)[:MAX_LABEL_TERMS]


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    include_rules, _ = _additional_rule_sections(
        metric.get("additional_rules")
    )
    parts = [
        str(metric.get("variable") or "").replace("_", " "),
        str(metric.get("worksheet") or "").replace("_", " "),
        str(metric.get("description") or ""),
        f"Formula: {metric.get('formula') or ''}",
        f"Remarks: {metric.get('remarks') or ''}",
        f"Eligible items to identify: {include_rules}",
    ]
    query = " ".join(part for part in parts if part.strip())
    return query[:MAX_RETRIEVAL_QUERY_CHARS]


def _table_structure_score(text: str) -> float:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return 0.0

    numeric_lines = sum(bool(NUMBER_RE.search(line)) for line in lines)
    multi_number_lines = sum(
        len(NUMBER_RE.findall(line)) >= 2 for line in lines
    )
    years = len(YEAR_RE.findall(text))
    units = float(bool(UNIT_RE.search(text)))
    headers = float(bool(TABLE_HINT_RE.search(text)))

    score = (
        0.35 * min(numeric_lines / len(lines) / 0.25, 1.0)
        + 0.25 * min(multi_number_lines / len(lines) / 0.15, 1.0)
        + 0.20 * min(years / 3, 1.0)
        + 0.10 * units
        + 0.10 * headers
    )
    return min(score, 1.0)


def _label_match_score(text: str, labels: List[str]) -> float:
    if not labels:
        return 0.0

    normalized = _normalize_text(text)
    hits = sum(label in normalized for label in labels)
    return hits / len(labels)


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
        scores = model.predict([
            (query, doc.page_content) for doc in docs
        ])
        return [float(score) for score in scores]
    except Exception:
        logger.exception("Financial cross-encoder reranking failed")
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []

    low, high = min(values), max(values)
    if high - low < 1e-9:
        return [0.5] * len(values)

    return [(value - low) / (high - low) for value in values]


def rerank_financial_chunks(
    docs: List[Document],
    query: str,
    *,
    variable: str,
    description: str,
    formula: str,
    remarks: str,
    additional_rules: str,
    model_name: str,
    top_n: int,
    w_semantic: float = 0.65,
    w_table: float = 0.15,
    w_label: float = 0.20,
    use_semantic: bool = True,
) -> List[Document]:
    docs = [
        doc for doc in docs
        if not _is_company_statement_text(doc.page_content)
    ]

    if not docs:
        return []

    labels = _label_terms(
        variable,
        description,
        formula,
        remarks,
        additional_rules,
        docs,
    )
    semantic_scores = (
        _cross_encoder_scores(docs, query, model_name)
        if use_semantic
        else [0.0] * len(docs)
    )
    semantic = _minmax(semantic_scores)
    scored = []

    for index, doc in enumerate(docs):
        table_score = _table_structure_score(doc.page_content)

        if (doc.metadata or {}).get("is_structured"):
            table_score = max(table_score, 0.65)

        score = (
            w_semantic * semantic[index]
            + w_table * table_score
            + w_label * _label_match_score(doc.page_content, labels)
        )

        page_number = _safe_int(
            (doc.metadata or {}).get("page_number"),
            0,
        )
        scored.append((score, page_number, doc))

    scored.sort(
        key=lambda item: (
            -round(item[0], 4),
            item[1],
            item[2].page_content,
        )
    )

    return [doc for _, _, doc in scored[:top_n]]


def _documents_to_lcel_chunks(
    documents: List[Document],
) -> List[Dict[str, Any]]:
    """Convert prepared LangChain documents to the custom index format."""
    chunks = []

    for document in documents:
        chunks.append({
            "text": document.page_content,
            "metadata": json.dumps(
                document.metadata or {},
                ensure_ascii=False,
                default=str,
            ),
        })

    return chunks


def _lcel_chunks_to_documents(
    chunks: List[Dict[str, Any]],
) -> List[Document]:
    """Convert custom retrieval results back to financial Documents."""
    documents = []

    for chunk in chunks or []:
        if not isinstance(chunk, dict):
            continue
        metadata = chunk.get("metadata") or {}

        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        documents.append(
            Document(
                page_content=str(chunk.get("text") or ""),
                metadata=metadata if isinstance(metadata, dict) else {},
            )
        )

    return documents


def _build_collection_name() -> str:
    return f"ragrecovery{uuid4().hex[:24]}"


def _build_index(
    prepared_docs: List[Document],
    collection_name: str,
    embedding_model_name: str,
) -> str:
    """Index structural chunks using the project's custom LlamaIndex layer."""
    chunks = _documents_to_lcel_chunks(prepared_docs)

    return index_chunks_llama(
        {
            "collection_name": collection_name,
            "chunks": chunks,
        },
        embedding_model_name=embedding_model_name,
        sentence_window_retrieval=False,
    )


def _build_retrieval_chain(
    embedding_model_name: str,
    similarity_top_k: int,
):
    """Build the LCEL retrieval stage using custom RAG components."""
    retrieve_step = RunnablePassthrough.assign(
        retrieved_chunks=RunnableLambda(
            retrieve_from_llama_store
        ).bind(
            embedding_model_name=embedding_model_name,
            similarity_top_k=similarity_top_k,
            hybrid_search_args=None,
            hierarch_retrieval=False,
        )
    )

    return retrieve_step


def _retrieve_financial_documents(
    retrieval_chain: Any,
    collection_name: str,
    query: str,
    metric: Dict[str, Any],
    settings: Any,
    top_n: int,
) -> List[Document]:
    result = retrieval_chain.invoke({
        "collection_name": collection_name,
        "question": query,
    })

    raw_chunks = result.get("retrieved_chunks", [])
    documents = _lcel_chunks_to_documents(raw_chunks)

    if getattr(settings, "rag_rerank_enabled", True):
        return rerank_financial_chunks(
            documents,
            query,
            variable=str(metric.get("variable") or ""),
            description=str(metric.get("description") or ""),
            formula=str(metric.get("formula") or ""),
            remarks=str(metric.get("remarks") or ""),
            additional_rules=str(metric.get("additional_rules") or ""),
            model_name=settings.rag_rerank_model,
            top_n=top_n,
            w_semantic=float(
                getattr(settings, "rag_rerank_w_semantic", 0.65)
            ),
            w_table=float(
                getattr(settings, "rag_rerank_w_table", 0.15)
            ),
            w_label=float(
                getattr(settings, "rag_rerank_w_label", 0.20)
            ),
        )

    return [
        doc for doc in documents
        if not _is_company_statement_text(doc.page_content)
    ][:top_n]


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


def _prepare_primary_documents(
    selected_pages: List[Dict[str, Any]],
    prepared_docs: List[Document],
) -> List[Document]:
    primary_pages = _primary_statement_page_numbers(selected_pages)
    primary_docs = []

    for document in prepared_docs:
        page_number = _safe_int(
            document.metadata.get("page_number"),
            -1,
        )

        if page_number not in primary_pages:
            continue

        metadata = dict(document.metadata or {})
        metadata["is_primary"] = True

        primary_docs.append(
            Document(
                page_content=document.page_content,
                metadata=metadata,
            )
        )

    return primary_docs


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
    minimum_confidence: float = DEFAULT_ALREADY_EXTRACTED_CONFIDENCE,
) -> str:
    lines = []
    worksheet_key = _normalize_name(worksheet)

    for year, items in answers_by_year.items():
        entries = []

        for item in items:
            if (
                _normalize_name(item.get("worksheet")) != worksheet_key
                or item.get("answer") in (None, "", "N/A")
                or _safe_float(item.get("confidence")) < minimum_confidence
            ):
                continue

            entries.append(
                f"{item.get('variable')}={item.get('answer')}"
            )

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))

    return "\n".join(lines)


def _format_source_fields(raw_fields: Any, answer: str) -> List[str]:
    fields = [
        str(field).strip()
        for field in (raw_fields or [])
        if str(field).strip()
    ]

    if not fields:
        return []

    formatted = []

    for field in fields:
        has_value = any(
            separator in field
            for separator in ("–", "—", " - ")
        )

        if has_value and re.search(r"\d", field):
            formatted.append(field)
        elif (
            answer
            and answer.upper() not in {"N/A", "NA", "NONE"}
            and len(fields) == 1
        ):
            formatted.append(f"{field} – {answer}")
        else:
            formatted.append(field)

    return formatted


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    variable = getattr(match, "variable", None)
    worksheet = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)

    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return

    if _normalize_name(variable) != _normalize_name(
        metric.get("variable")
    ):
        return

    if _normalize_name(worksheet) != _normalize_name(
        metric.get("worksheet")
    ):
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
            == _normalize_name(variable)
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(worksheet)
            and item.get("answer") == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": confidence,
                "source_fields": _format_source_fields(
                    getattr(match, "source_fields", None),
                    str(answer),
                ),
                "source_heading": getattr(
                    match, "source_heading", None
                ),
                "source_text": getattr(match, "source_text", None) or "",
                "page_number": page_number,
                "formula": metric.get("formula"),
                "source_link": build_hyperlink(
                    page_number,
                    source_link,
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            doc.metadata.get("page_number"),
                            -1,
                        ),
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ],
            })
            break


def _build_deterministic_llm(settings: Any):
    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )

    try:
        return llm.bind(temperature=0.0, seed=42)
    except Exception:
        return llm.bind(temperature=0.0)


def _find_metric_supporting_docs(
    metric: Dict[str, Any],
    prepared_docs: List[Document],
    primary_page_numbers: set,
    settings: Any,
    top_n: int,
) -> Tuple[List[Document], List[int]]:
    """Rank non-primary pages using the selected metric's own details."""
    docs_by_page: Dict[int, List[Document]] = {}

    for document in prepared_docs:
        page_number = _safe_int(
            (document.metadata or {}).get("page_number"),
            -1,
        )
        if page_number < 0 or page_number in primary_page_numbers:
            continue
        docs_by_page.setdefault(page_number, []).append(document)

    if not docs_by_page:
        return [], []

    page_candidates = []
    for page_number, page_docs in docs_by_page.items():
        page_text = "\n\n".join(
            document.page_content for document in page_docs
        )
        if _is_company_statement_text(page_text):
            continue

        page_candidates.append(Document(
            page_content=page_text,
            metadata={
                "page_number": page_number,
                "is_structured": any(
                    bool((document.metadata or {}).get("is_structured"))
                    for document in page_docs
                ),
            },
        ))

    if not page_candidates:
        return [], []

    ranked_pages = rerank_financial_chunks(
        page_candidates,
        _build_retrieval_query(metric),
        variable=str(metric.get("variable") or ""),
        description=str(metric.get("description") or ""),
        formula=str(metric.get("formula") or ""),
        remarks=str(metric.get("remarks") or ""),
        additional_rules=str(metric.get("additional_rules") or ""),
        model_name=settings.rag_rerank_model,
        top_n=min(max(top_n, 1), len(page_candidates)),
        w_semantic=(
            float(getattr(settings, "rag_rerank_w_semantic", 0.65))
            if getattr(settings, "rag_rerank_enabled", True)
            else 0.0
        ),
        w_table=float(
            getattr(settings, "rag_rerank_w_table", 0.15)
        ),
        w_label=float(
            getattr(settings, "rag_rerank_w_label", 0.20)
        ),
        use_semantic=bool(getattr(settings, "rag_rerank_enabled", True)),
    )

    selected_page_numbers = sorted({
        _safe_int(doc.metadata.get("page_number"), -1)
        for doc in ranked_pages
        if _safe_int(doc.metadata.get("page_number"), -1) >= 0
    })
    selected_page_set = set(selected_page_numbers)
    supporting_docs = [
        document
        for document in prepared_docs
        if _safe_int(
            (document.metadata or {}).get("page_number"),
            -1,
        ) in selected_page_set
    ]

    return supporting_docs, selected_page_numbers


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    excel_data: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    retrieval_chain: Any,
    collection_name: str,
    primary_docs: List[Document],
    structured_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_top_n: int,
    errors: List[str],
    supporting_docs: Optional[List[Document]] = None,
    retry_years_by_metric: Optional[
        Dict[Tuple[str, str], List[Any]]
    ] = None,
) -> None:
    for metric in metrics:
        variable = str(metric.get("variable") or "")
        worksheet = str(metric.get("worksheet") or "")
        metric_key = (worksheet, variable)

        metric_years = (
            retry_years_by_metric.get(metric_key, years)
            if retry_years_by_metric is not None
            else years
        )

        query = _build_retrieval_query(metric)
        user_prompt = get_user_prompt([metric])

        try:
            retrieved_docs = _retrieve_financial_documents(
                retrieval_chain,
                collection_name,
                query,
                metric,
                settings,
                retrieve_top_n,
            )

            context_docs = list(primary_docs)
            primary_pages = {
                _safe_int(doc.metadata.get("page_number"), -1)
                for doc in primary_docs
            }

            candidate_docs = list(retrieved_docs)
            candidate_keys = {
                (
                    _safe_int(doc.metadata.get("page_number"), -1),
                    doc.page_content,
                )
                for doc in candidate_docs
            }
            for document in supporting_docs or []:
                key = (
                    _safe_int(document.metadata.get("page_number"), -1),
                    document.page_content,
                )
                if key not in candidate_keys:
                    candidate_docs.append(document)
                    candidate_keys.add(key)

            seen = set()

            for document in candidate_docs:
                if _is_company_statement_text(document.page_content):
                    continue

                key = (
                    document.metadata.get("page_number"),
                    document.page_content,
                )

                if key[0] in primary_pages or key in seen:
                    continue

                context_docs.append(document)
                seen.add(key)

            context = "\n\n".join(
                _context_for_document(document)
                for document in context_docs
            )

            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
                minimum_confidence=float(getattr(
                    settings,
                    "rag_already_extracted_min_confidence",
                    DEFAULT_ALREADY_EXTRACTED_CONFIDENCE,
                )),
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

            response: MultiYearExtractionResponse = (
                structured_llm.invoke(messages)
            )
            errors.extend(response.errors or [])

            for match in response.answers or []:
                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=metric_years,
                    retrieved_docs=candidate_docs,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(
                f"rag_recovery metric '{variable}' error: {exc}"
            )
            logger.exception(
                "RAG recovery failed for metric %s",
                variable,
            )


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

        if matching is None or str(
            matching.get("answer") or ""
        ).upper() in {"", "N/A", "NA", "NONE"}:
            missing_years.append(year)

    return missing_years


def _resolve_interactive_metric(
    metric: Dict[str, Any],
    excel_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge the manually selected metric with its parsed template row."""
    worksheet = str(metric.get("worksheet") or "").strip()
    variable = str(metric.get("variable") or "").strip()

    if not worksheet or not variable:
        raise ValueError("Metric must include worksheet and variable.")

    template_metric = next(
        (
            item for item in excel_data
            if (
                _normalize_name(item.get("worksheet"))
                == _normalize_name(worksheet)
                and _normalize_name(item.get("variable"))
                == _normalize_name(variable)
            )
        ),
        {},
    )

    resolved = dict(template_metric)
    resolved.update(metric)
    resolved["worksheet"] = worksheet
    resolved["variable"] = variable

    rules = resolved.get("additional_rules")
    if rules is None:
        resolved["additional_rules"] = ""
    elif isinstance(rules, list):
        resolved["additional_rules"] = "\n".join(
            str(rule).strip() for rule in rules if str(rule).strip()
        )
    else:
        resolved["additional_rules"] = str(rules).strip()

    return resolved


def rag_recovery_interactive(
    selected_pages: List[Dict[str, Any]],
    metric: Dict[str, Any],
    excel_data: Optional[List[Dict[str, Any]]] = None,
    pdf_file_name: str = "",
) -> Dict[str, Any]:
    """Run RAG recovery for one manually selected template metric."""
    template_data = [dict(item) for item in (excel_data or [])]
    resolved_metric = _resolve_interactive_metric(metric, template_data)
    input_page_count = len(selected_pages or [])
    selected_pages = sorted(
        selected_pages or [],
        key=_page_number,
    )
    selected_pages = _filter_consolidated_pages(selected_pages)
    filtered_page_count = len(selected_pages)
    errors = []

    if not selected_pages:
        return {
            "status": "skipped",
            "metric": resolved_metric,
            "years": [],
            "answers": [],
            "answers_by_year": {},
            "errors": ["rag_recovery_interactive skipped: no selected_pages"],
            "use_rag": False,
        }

    primary_page_numbers = _primary_statement_page_numbers(selected_pages)
    primary_year_pages = [
        page for page in selected_pages
        if _page_number(page) in primary_page_numbers
    ]
    years = detect_years(primary_year_pages or selected_pages) or [None]
    answers_by_year = {
        year: [_empty_answer(resolved_metric)]
        for year in years
    }

    settings = get_settings()
    source_link = (
        str(getattr(settings, "sharepoint_link", "") or "")
        + (pdf_file_name or "").replace(" ", "%20")
    )
    chunk_size = max(
        _safe_int(settings.rag_chunk_size, DEFAULT_CHUNK_SIZE), 1
    )
    chunk_overlap = min(
        max(_safe_int(settings.rag_chunk_overlap, DEFAULT_CHUNK_OVERLAP), 0),
        chunk_size - 1,
    )
    top_k = max(
        _safe_int(settings.rag_similarity_top_k, DEFAULT_SIMILARITY_TOP_K),
        1,
    )
    rerank_top_n = max(
        _safe_int(settings.rag_rerank_top_n, DEFAULT_RERANK_TOP_N), 1
    )
    retrieve_multiplier = max(
        _safe_int(
            getattr(
                settings,
                "rag_retrieve_multiplier",
                DEFAULT_RETRIEVE_MULTIPLIER,
            ),
            DEFAULT_RETRIEVE_MULTIPLIER,
        ),
        1,
    )
    retrieve_k = max(top_k * retrieve_multiplier, 1)
    layout_batch_size = max(
        _safe_int(
            getattr(
                settings,
                "rag_layout_batch_size",
                DEFAULT_LAYOUT_BATCH_SIZE,
            ),
            DEFAULT_LAYOUT_BATCH_SIZE,
        ),
        1,
    )
    layout_max_input_chars = max(
        _safe_int(
            getattr(
                settings,
                "rag_layout_max_input_chars",
                DEFAULT_LAYOUT_MAX_INPUT_CHARS,
            ),
            DEFAULT_LAYOUT_MAX_INPUT_CHARS,
        ),
        chunk_size,
    )
    support_page_top_n = max(
        _safe_int(
            getattr(
                settings,
                "rag_support_page_top_n",
                DEFAULT_SUPPORT_PAGE_TOP_N,
            ),
            DEFAULT_SUPPORT_PAGE_TOP_N,
        ),
        1,
    )
    collection_name = _build_collection_name()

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
                "status": "error",
                "metric": resolved_metric,
                "years": years,
                "answers": answers_by_year.get(years[0], []),
                "answers_by_year": answers_by_year,
                "errors": errors + [
                    "rag_recovery_interactive: no chunks were prepared"
                ],
                "use_rag": False,
            }

        collection_name = _build_index(
            prepared_docs,
            collection_name,
            settings.rag_embedding_model,
        )
        primary_docs = _prepare_primary_documents(
            selected_pages,
            prepared_docs,
        )
        supporting_docs, supporting_page_numbers = (
            _find_metric_supporting_docs(
                metric=resolved_metric,
                prepared_docs=prepared_docs,
                primary_page_numbers=primary_page_numbers,
                settings=settings,
                top_n=support_page_top_n,
            )
        )
        if not supporting_docs:
            errors.append(
                "No non-primary supporting pages were ranked. "
                "Check whether all parsed report pages were supplied and "
                "whether the metric description and Include rules "
                "are informative."
            )
        retrieval_chain = _build_retrieval_chain(
            embedding_model_name=settings.rag_embedding_model,
            similarity_top_k=retrieve_k,
        )
        structured_llm = (
            llm.with_structured_output(MultiYearExtractionResponse)
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )
    except Exception as exc:
        logger.exception("Failed to prepare or index report pages")
        return {
            "status": "error",
            "metric": resolved_metric,
            "years": years,
            "answers": answers_by_year.get(years[0], []),
            "answers_by_year": answers_by_year,
            "errors": errors + [
                f"Failed to prepare/index report pages: {exc}"
            ],
            "use_rag": False,
        }

    _extract_metric_pass(
        metrics=[resolved_metric],
        excel_data=template_data or [resolved_metric],
        years=years,
        answers_by_year=answers_by_year,
        retrieval_chain=retrieval_chain,
        collection_name=collection_name,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_top_n=rerank_top_n,
        errors=errors,
        supporting_docs=supporting_docs,
    )

    missing_years = _metric_missing_years(
        resolved_metric,
        answers_by_year,
    )
    if missing_years:
        _extract_metric_pass(
            metrics=[resolved_metric],
            excel_data=template_data or [resolved_metric],
            years=years,
            answers_by_year=answers_by_year,
            retrieval_chain=_build_retrieval_chain(
                embedding_model_name=settings.rag_embedding_model,
                similarity_top_k=retrieve_k * 2,
            ),
            collection_name=collection_name,
            primary_docs=primary_docs,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            retrieve_top_n=rerank_top_n + 4,
            errors=errors,
            supporting_docs=supporting_docs,
            retry_years_by_metric={
                (
                    str(resolved_metric.get("worksheet") or ""),
                    str(resolved_metric.get("variable") or ""),
                ): missing_years
            },
        )

    latest = years[0] if years else None
    answers = answers_by_year.get(latest, [])

    return {
        "status": "completed",
        "metric": resolved_metric,
        "years": [year for year in years if year is not None],
        "answers": answers,
        "answers_by_year": answers_by_year,
        "input_page_count": input_page_count,
        "pages_after_filter": filtered_page_count,
        "prepared_page_count": len({
            _safe_int(doc.metadata.get("page_number"), -1)
            for doc in prepared_docs
            if _safe_int(doc.metadata.get("page_number"), -1) >= 0
        }),
        "primary_pages_included": sorted(primary_page_numbers),
        "supporting_pages_included": supporting_page_numbers,
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": collection_name,
    }


```
