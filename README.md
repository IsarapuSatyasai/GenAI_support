### PROMPT
```python

"""RAG recovery prompts using template-driven extraction rules."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst mapping audited financial statements into CreditLens templates.

## Core Extraction Rules

1. Consolidated Figures Only: Extract strictly from consolidated financial statements and their accompanying notes. Never use standalone parent-company figures when consolidated figures are available.

2. Exact Units and Period Alignment: Preserve the exact scale and units printed in the financial statements. Match every figure to the correct fiscal year.

3. Sign Conventions:
   - Revenue, gains, interest received, financial income, and headcount are positive.
   - Costs, expenses, interest paid, tax expenses, and losses are negative.
   - Preserve the appropriate sign for tax benefits and other credits.

4. No Duplicate Double-Counting: Never reuse the same underlying amount across multiple distinct metrics unless an applicable template rule explicitly permits it.

5. Strict Grounding and Nulls: Extract only values explicitly supported by the retrieved financial report context. If a value cannot be reliably identified, return N/A.

6. Mandatory Source Tracking:
   - Populate source_fields with the exact report line name and printed value.
   - Populate source_text with the supporting text and numbers from the financial report.

7. Prefer N/A Over Weak Matches: Do not infer values from narrative commentary, unrelated disclosures, or unsupported assumptions.

8. Follow the worksheet-specific and metric-specific Additional Rules provided in the user prompt. Apply the relevant rules when extracting each metric.

9. Calculated metrics must follow the instructions provided in the Additional Rules. Do not independently extract a calculated subtotal when the template identifies it as a calculated row.
"""


def get_additional_rules(excel_data: list, worksheet: str) -> str:
    """Collect Additional Rules for a worksheet from the template."""
    general_rules = []
    metric_rules = []

    for item in excel_data:
        if item.get("worksheet") != worksheet:
            continue

        rule = item.get("additional_rules")
        if not isinstance(rule, str) or not rule.strip():
            continue

        variable = str(item.get("variable") or "").strip()

        if item.get("rule_type") == "general":
            general_rules.append(rule.strip())
        else:
            metric_rules.append((variable, rule.strip()))

    sections = []

    if general_rules:
        sections.append(
            "GENERAL EXTRACTION PRINCIPLES\n"
            + "\n\n".join(general_rules)
        )

    if metric_rules:
        metric_text = "\n\n".join(
            f"{variable}\n{rule}" if variable else rule
            for variable, rule in metric_rules
        )
        sections.append(
            "METRIC-SPECIFIC AND CALCULATED SUBTOTAL RULES\n"
            + metric_text
        )

    return "\n\n".join(sections)


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    excel_data: list,
    worksheet: str = "",
    already_extracted: str = "",
) -> str:
    """Construct the user prompt for single-metric RAG extraction."""
    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object per requested year for the target variable."
        )
    else:
        year_block = "Extract the most recent fiscal period available."

    rules_block = get_additional_rules(excel_data, worksheet)

    extracted_block = (
        f"Already extracted lines in `{worksheet}` "
        f"(do NOT duplicate these amounts):\n"
        f"{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_block}\n\n"
        f"Worksheet: {worksheet}\n\n"
        f"Additional Rules:\n{rules_block}\n\n"
        f"{extracted_block}"
        f"Metric to extract:\n{user_prompt}\n\n"
        f"Retrieved financial report context:\n{context}"
    )

```
### USER_PROMPT
```python
"""Collect all metrics for defining user prompt"""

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
    
# def get_user_prompt(metrics: list) -> str:
#     variables_to_extract = []
#     active_worksheet = ""
#     for item in metrics:
#         if item["worksheet"] != active_worksheet:
#             active_worksheet = item["worksheet"]
#             variables_to_extract.append(f"Table: {item['worksheet']}")
#         var_req = f"\n- Variable: '{item['variable']}' (Description: {item.get('description', '')})"
#         variables_to_extract.append(var_req)

#     variables_list_str = "\n".join(variables_to_extract)
#     return variables_list_str
```

### READ_CREDITLENS_TEMPLATE
```python

"""
Read CreditLens template saved in an Excel file.
Each worksheet contains metrics, definitions, and Additional Rules.
"""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """Read metrics and Additional Rules from the CreditLens template."""
    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, pd_df in creditlens_dfs.items():
            for _, row in pd_df.iterrows():
                variable = row.get("Variable")
                additional_rules = row.get("Additional Rules")

                if pd.isna(variable):
                    variable = None

                if pd.isna(additional_rules):
                    additional_rules = None

                if variable == "table_description":
                    if additional_rules:
                        creditlens_metrics.append({
                            "worksheet": worksheet_name,
                            "row_id": row.get("No"),
                            "variable": variable,
                            "additional_rules": additional_rules,
                            "rule_type": "general",
                        })
                    continue

                if not variable or variable == "table_name":
                    continue

                creditlens_metrics.append({
                    "worksheet": worksheet_name,
                    "row_id": row.get("No"),
                    "variable": variable,
                    "description": (
                        row.get("Description")
                        if pd.notna(row.get("Description"))
                        else None
                    ),
                    "formula": (
                        row.get("Formula")
                        if pd.notna(row.get("Formula"))
                        else None
                    ),
                    "remarks": (
                        row.get("Remarks")
                        if pd.notna(row.get("Remarks"))
                        else None
                    ),
                    "additional_rules": additional_rules,
                })

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as e:
        return {
            "excel_data": {},
            "errors": [f"Excel read error: {str(e)}"],
        }

```



### RAG_RECOVERY_NODE
```python
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4
import ast
import logging
import math
import os
import re
import unicodedata

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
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

TEST_WORKSHEET = "Income_Statement"

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])(?:\(\s*)?[-+]?\d+(?:[,.\s]\d{3})*(?:[,.]\d+)?\s*\)?(?![\w])"
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:consolidated\s+(?:statement|balance\s+sheet|"
    r"income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2})",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?)\b|[€$]\s*['’]?000",
    re.IGNORECASE,
)
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
_COMPANY_SECTION_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|"
    r"comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)
_CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|statements|balance\s+sheet|income|"
    r"financial\s+statements?|profit|cash\s*flows?)\b",
    re.IGNORECASE,
)
_PRIMARY_TITLE_RE = re.compile(
    r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|balance\s+sheets?)\b",
    re.IGNORECASE,
)
_CALCULATED_RULE_RE = re.compile(
    r"\bcalculated\b.{0,120}\bdo\s+not\s+extract\b",
    re.IGNORECASE | re.DOTALL,
)
_FORMULA_RULE_RE = re.compile(
    r"\bformula\s*:\s*(.+?)(?=\.\s+(?:Use|Treat|Do|Exclude|A verified|"
    r"Verified|Retain|This|If|When|Never)\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_STOP_WORDS = {
    "the", "and", "for", "from", "with", "that", "this", "those", "these",
    "into", "under", "over", "where", "when", "which", "what", "their",
    "there", "here", "only", "also", "such", "than", "then", "them",
    "they", "have", "has", "had", "was", "were", "are", "is", "be",
    "been", "being", "not", "but", "or", "as", "at", "by", "of", "to",
    "in", "on", "an", "a", "any", "all", "each", "other", "total",
    "amount", "amounts", "value", "values", "line", "lines", "item", "items",
    "metric", "metrics", "template", "source", "reported", "report", "company",
    "business", "current", "period", "year", "years", "financial", "statement",
    "statements", "must", "should", "will", "may", "can", "only", "when",
}


def _normalize_name(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _normalize_text(value: Any) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", str(value or "")),
    ).strip().casefold()


def _page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _page_number(page: Dict[str, Any]) -> int:
    value = page.get("page_number")
    if value is None:
        value = page.get("page")
    return _safe_int(value)


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    page = _safe_int(page_number)
    return build_hyperlink(page, source_link) if page >= 0 else "N/A"


def _as_text_list(value: Any) -> List[str]:
    if value is None:
        return []
    values = [value] if isinstance(value, str) else value
    try:
        return [str(item).strip() for item in values if str(item).strip()]
    except TypeError:
        return [str(values).strip()] if str(values).strip() else []


def _signed_number(value: Any) -> Optional[float]:
    text = str(value or "").strip()
    if not text or text.upper() in {"N/A", "NA", "NONE", "NULL"}:
        return None

    token = re.sub(r"\s+", "", text)
    negative = (token.startswith("(") and token.endswith(")")) or token.startswith("-")
    token = token.strip("() +-+")
    if not token:
        return None

    if "." in token and "," in token:
        decimal_mark = "." if token.rfind(".") > token.rfind(",") else ","
        thousands_mark = "," if decimal_mark == "." else "."
        token = token.replace(thousands_mark, "").replace(decimal_mark, ".")
    elif token.count(",") + token.count(".") > 1:
        mark = "," if token.rfind(",") > token.rfind(".") else "."
        parts = token.split(mark)
        token = (
            "".join(parts)
            if len(parts[-1]) == 3
            else "".join(parts[:-1]) + "." + parts[-1]
        )
    elif "," in token or "." in token:
        mark = "," if "," in token else "."
        left, right = token.rsplit(mark, 1)
        token = (
            left + right
            if len(right) == 3 and left.isdigit()
            else left + "." + right
        )

    try:
        number = float(token)
    except ValueError:
        return None
    return -abs(number) if negative else number


def _numeric_values(text: str) -> List[float]:
    values = []
    for match in _NUMBER_RE.finditer(text or ""):
        value = _signed_number(match.group(0))
        if value is not None:
            values.append(value)
    return values


def _format_signed(value: float) -> str:
    return f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"


def _format_source_fields(raw_fields: Any, answer: str = "") -> List[str]:
    return _as_text_list(raw_fields)


def _get_metric_rules(metric: Dict[str, Any]) -> str:
    return str(metric.get("additional_rules") or "").strip()


def _worksheet_general_rules(
    template_data: List[Dict[str, Any]],
    worksheet: str,
) -> List[Dict[str, Any]]:
    worksheet_key = _normalize_name(worksheet)
    return [
        item for item in template_data
        if _normalize_name(item.get("worksheet")) == worksheet_key
        and item.get("rule_type") == "general"
        and str(item.get("additional_rules") or "").strip()
    ]


def _prompt_rules_for_metric(
    metric: Dict[str, Any],
    template_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    worksheet_key = _normalize_name(metric.get("worksheet"))
    variable_key = _normalize_name(metric.get("variable"))
    general_rules = _worksheet_general_rules(
        template_data, str(metric.get("worksheet") or "")
    )
    metric_rules = [
        item for item in template_data
        if _normalize_name(item.get("worksheet")) == worksheet_key
        and _normalize_name(item.get("variable")) == variable_key
        and item.get("rule_type") != "general"
    ]
    return general_rules + metric_rules


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1800]
    return bool(
        _COMPANY_STATEMENT_RE.search(head)
        and not _CONSOLIDATED_RE.search(head)
    )


def _filter_consolidated_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    has_consolidated = any(
        _CONSOLIDATED_RE.search(_page_text(page)[:1800])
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
        head = text[:1800]
        if _COMPANY_SECTION_RE.search(head) and not _CONSOLIDATED_RE.search(head):
            in_company_section = True
        if not in_company_section and not _is_company_statement_text(text):
            filtered.append(page)
    return filtered


def identify_primary_statement_documents(pages: List[Dict[str, Any]]) -> List[Document]:
    """Identify consolidated primary statements without worksheet-specific mappings."""
    documents, seen_pages = [], set()
    for page in pages:
        text = _page_text(page)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        page_number = _page_number(page)
        if (
            len(lines) < 2
            or not _PRIMARY_TITLE_RE.match(lines[0])
            or re.fullmatch(r"\d+", lines[1])
            or page_number in seen_pages
            or _is_company_statement_text(text)
        ):
            continue
        seen_pages.add(page_number)
        documents.append(
            Document(
                page_content=text,
                metadata={"page_number": page_number, "is_primary": True},
            )
        )
    return documents


def _build_inmemory_index(
    selected_pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
    primary_page_numbers: Optional[Set[int]] = None,
) -> Optional[Chroma]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    documents = []
    primary_page_numbers = primary_page_numbers or set()

    for page in selected_pages:
        text = _page_text(page)
        if not text.strip() or _is_company_statement_text(text):
            continue
        page_number = _page_number(page)
        categories = page.get("categories") or []
        metadata = {
            "page_number": page_number,
            "is_primary": page_number in primary_page_numbers,
            "categories": (
                ",".join(map(str, categories))
                if isinstance(categories, list)
                else str(categories)
            ),
        }
        if len(text) <= page_char_limit:
            documents.append(Document(page_content=text, metadata=metadata))
        else:
            documents.extend(splitter.create_documents([text], metadatas=[metadata]))

    if not documents:
        return None

    return Chroma.from_documents(
        documents,
        embedding_model,
        ids=[f"rag_{index:06d}" for index in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def extract_metric_search_terms(metric: Dict[str, Any]) -> List[str]:
    """Build generic retrieval terms from template metadata, not metric dictionaries."""
    values = [
        metric.get("variable"),
        metric.get("description"),
        metric.get("remarks"),
        metric.get("search_terms"),
        metric.get("keywords"),
    ]
    text = " ".join(" ".join(_as_text_list(value)) for value in values if value)
    tokens = re.findall(r"[a-z][a-z0-9&'/-]{2,}", _normalize_text(text))
    return list(dict.fromkeys(token for token in tokens if token not in _STOP_WORDS))


def build_metric_retrieval_query(metric: Dict[str, Any]) -> str:
    """Build a focused query from metric definitions and optional keywords."""
    parts = [
        metric.get("variable"),
        metric.get("description"),
        metric.get("remarks"),
        " ".join(_as_text_list(metric.get("search_terms"))),
        " ".join(_as_text_list(metric.get("keywords"))),
    ]
    query = " ".join(str(part).strip() for part in parts if part)
    return re.sub(r"\s+", " ", query).strip()[:1600]


def _table_structure_score(text: str) -> float:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return 0.0
    numeric_lines = sum(bool(_NUMBER_RE.search(line)) for line in lines)
    multi_number_lines = sum(len(_NUMBER_RE.findall(line)) >= 2 for line in lines)
    density = numeric_lines / len(lines)
    multi_density = multi_number_lines / len(lines)
    year_score = min(len(_YEAR_RE.findall(text)) / 3, 1.0)
    unit_score = float(bool(_UNIT_RE.search(text)))
    heading_score = float(bool(_TABLE_HINT_RE.search(text)))
    return min(
        0.35 * min(density / 0.25, 1.0)
        + 0.25 * min(multi_density / 0.15, 1.0)
        + 0.20 * year_score
        + 0.10 * unit_score
        + 0.10 * heading_score,
        1.0,
    )


def _label_match_score(text: str, labels: List[str]) -> float:
    if not labels:
        return 0.0
    normalized = _normalize_text(text)
    hits = sum(
        bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", normalized))
        for term in labels
    )
    return hits / len(labels)


@lru_cache(maxsize=2)
def _reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _cross_encoder_scores(
    docs: List[Document], query: str, model_name: str
) -> List[float]:
    if not docs:
        return []
    try:
        pairs = [(query, doc.page_content) for doc in docs]
        scores = _reranker(model_name).predict(pairs)
        return [float(score) for score in scores]
    except Exception:
        logger.exception("Cross-encoder reranking failed; using neutral scores")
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
    metric: Dict[str, Any],
    model_name: str,
    top_n: int,
    w_semantic: float = 0.45,
    w_table: float = 0.25,
    w_label: float = 0.20,
    w_primary: float = 0.10,
    use_cross_encoder: bool = True,
) -> List[Document]:
    candidates = [
        doc for doc in docs
        if not _is_company_statement_text(doc.page_content or "")
    ]
    if not candidates:
        return []

    semantic = (
        _minmax(_cross_encoder_scores(candidates, query, model_name))
        if use_cross_encoder else [0.0] * len(candidates)
    )
    labels = extract_metric_search_terms(metric)
    weights = (w_semantic, w_table, w_label, w_primary)
    weight_total = max(sum(weights), 1e-9)
    scored = []

    for index, doc in enumerate(candidates):
        text = doc.page_content or ""
        score = (
            w_semantic * semantic[index]
            + w_table * _table_structure_score(text)
            + w_label * _label_match_score(text, labels)
            + w_primary * float(bool((doc.metadata or {}).get("is_primary")))
        ) / weight_total
        page_number = _safe_int((doc.metadata or {}).get("page_number"))
        scored.append((score, page_number, doc))

    scored.sort(
        key=lambda item: (
            -round(item[0], 5), item[1], item[2].page_content or ""
        )
    )
    return [doc for _, _, doc in scored[:top_n]]


def identify_relevant_statement_documents(
    retrieved_docs: List[Document],
    primary_docs: List[Document],
    query: str,
    metric: Dict[str, Any],
    model_name: str,
    top_n: int,
    weights: Tuple[float, float, float, float],
    use_cross_encoder: bool = True,
) -> List[Document]:
    """Rank retrieved chunks and primary statements together; no worksheet-name map."""
    unique_docs = []
    seen = set()
    for doc in retrieved_docs + primary_docs:
        key = (_safe_int((doc.metadata or {}).get("page_number")), doc.page_content)
        if key not in seen and not _is_company_statement_text(doc.page_content or ""):
            unique_docs.append(doc)
            seen.add(key)
    return rerank_financial_chunks(
        unique_docs,
        query,
        metric=metric,
        model_name=model_name,
        top_n=top_n,
        w_semantic=weights[0],
        w_table=weights[1],
        w_label=weights[2],
        w_primary=weights[3],
        use_cross_encoder=use_cross_encoder,
    )


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
    minimum_confidence: float,
) -> str:
    lines = []
    worksheet_key = _normalize_name(worksheet)
    for year, items in answers_by_year.items():
        entries = []
        for item in items:
            if (
                _normalize_name(item.get("worksheet")) != worksheet_key
                or item.get("rag_extracted") != "Yes"
                or str(item.get("answer") or "").upper()
                in {"N/A", "NA", "NONE", "NULL"}
                or _safe_float(item.get("confidence")) < minimum_confidence
            ):
                continue
            source = "; ".join(_as_text_list(item.get("source_fields")))
            entries.append(
                f"{item.get('variable')}={item.get('answer')}; source={source}"
            )
        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + " | ".join(entries))
    return "\n".join(lines)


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


def _resolve_year(value: Any, years: List[Any]) -> Any:
    if value is None or str(value).strip() == "":
        return years[0] if len(years) == 1 else None
    if value in years:
        return value
    normalized = str(value).strip()
    return next((year for year in years if str(year).strip() == normalized), None)


def _tokenize_evidence(text: str) -> Set[str]:
    tokens = set()
    for token in re.findall(r"[a-z][a-z0-9]{2,}", _normalize_text(text)):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("es") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 3:
            token = token[:-1]
        if token not in _STOP_WORDS:
            tokens.add(token)
    return tokens


def _metric_evidence_terms(metric: Dict[str, Any]) -> Set[str]:
    text = " ".join(
        str(metric.get(key) or "")
        for key in ("variable", "description", "remarks", "search_terms", "keywords")
    )
    return _tokenize_evidence(text)


def _evidence_relevance_score(metric: Dict[str, Any], evidence: str) -> float:
    terms = _metric_evidence_terms(metric)
    evidence_terms = _tokenize_evidence(evidence)
    if not terms:
        return 1.0
    return len(terms & evidence_terms) / len(terms)


def _extract_excluded_phrases(rule_text: str) -> List[Set[str]]:
    patterns = (
        r"\bexclude\s+(.+?)(?=\.|;|$)",
        r"\b(?:do not include|never include)\s+(.+?)(?=\bunless\b|\.|;|$)",
        r"\bdo not substitute\s+(.+?)(?=\.|;|$)",
        r"\bdo not use\s+(.+?)\s+as\s+(?:a\s+)?(?:substitute|proxy|replacement)\b",
    )
    phrases, seen = [], set()
    for pattern in patterns:
        for match in re.finditer(pattern, rule_text or "", re.IGNORECASE | re.DOTALL):
            phrases = re.split(
                r"[,;]|\band\b|\bor\b",
                match.group(1),
                flags=re.IGNORECASE,
            )
            for phrase in phrases:
                terms = _tokenize_evidence(phrase)
                if len(terms) < 2:
                    continue
                key = tuple(sorted(terms))
                if key not in seen:
                    phrases.append(terms)
                    seen.add(key)
    return phrases


def _evidence_violates_exclusions(metric: Dict[str, Any], evidence: str) -> bool:
    evidence_terms = _tokenize_evidence(evidence)
    for excluded_terms in _extract_excluded_phrases(_get_metric_rules(metric)):
        overlap = len(excluded_terms & evidence_terms) / len(excluded_terms)
        if overlap >= 0.80:
            return True
    return False


def get_template_sign_convention(
    metric: Dict[str, Any], general_rules: str = ""
) -> Optional[int]:
    """Resolve sign from explicit template metadata and generic accounting language."""
    structured = _normalize_text(
        metric.get("sign_convention") or metric.get("sign") or ""
    )
    metric_rules = _get_metric_rules(metric)

    if structured in {"negative", "expense", "-1", "-"}:
        return -1
    if structured in {"positive", "income", "1", "+"}:
        return 1

    explicit_rules = " ".join((structured, metric_rules))
    if re.search(
        r"\b(?:record|present|show|return|normalize)\b[^.;]{0,100}\bas\s+negative\b",
        explicit_rules,
        re.IGNORECASE,
    ):
        return -1
    if re.search(
        r"\b(?:record|present|show|return|normalize)\b[^.;]{0,100}\bas\s+positive\b",
        explicit_rules,
        re.IGNORECASE,
    ):
        return 1
    if re.search(
        r"\bpreserve\s+(?:the\s+)?source\s+sign\b",
        metric_rules,
        re.IGNORECASE,
    ):
        return None

    variable_text = _normalize_text(metric.get("variable"))
    negative_terms = re.compile(
        r"\b(expense|expenses|cost|costs|loss|losses|paid|payment|payments|tax)\b"
    )
    positive_terms = re.compile(
        r"\b(revenue|sales|gain|gains|received|headcount|employees|"
        r"employee count|income)\b"
    )

    if negative_terms.search(variable_text):
        return -1
    if positive_terms.search(variable_text):
        return 1

    description_text = _normalize_text(metric.get("description"))
    if negative_terms.search(description_text):
        return -1
    if positive_terms.search(description_text):
        return 1

    # General worksheet rules define the accounting sign policy; the metric wording
    # determines which side of that policy applies.
    general_text = _normalize_text(general_rules)
    if re.search(r"\bcosts?, expenses?, .*?losses? .*?negative\b", general_text):
        if negative_terms.search(variable_text + " " + description_text):
            return -1
    if re.search(r"\brevenue, gains, .*?positive\b", general_text):
        if positive_terms.search(variable_text + " " + description_text):
            return 1
    return None


def apply_template_sign_conventions(
    answer: Any,
    metric: Dict[str, Any],
    general_rules: str = "",
) -> Tuple[str, Optional[str]]:
    value = _signed_number(answer)
    if value is None or value == 0:
        return str(answer), None
    sign = get_template_sign_convention(metric, general_rules)
    if sign is None:
        return str(answer), None
    adjusted = abs(value) * sign
    if math.isclose(adjusted, value, rel_tol=1e-9, abs_tol=1e-9):
        return str(answer), None
    return _format_signed(adjusted), "Sign normalized using template sign convention."


def _amount_is_supported(answer: Any, source_fields: List[str]) -> bool:
    answer_value = _signed_number(answer)
    if answer_value is None or not source_fields:
        return False
    source_values = [
        number for field in source_fields
        for number in _numeric_values(field)
    ]
    return any(
        math.isclose(abs(answer_value), abs(source_value), rel_tol=1e-6, abs_tol=0.5)
        for source_value in source_values
    )


def _page_supports_year(
    page_number: int, year: Any, retrieved_docs: List[Document]
) -> bool:
    page_texts = [
        doc.page_content or ""
        for doc in retrieved_docs
        if _safe_int((doc.metadata or {}).get("page_number")) == page_number
    ]
    if not page_texts:
        return False
    page_years = set(_YEAR_RE.findall("\n".join(page_texts)))
    return not page_years or str(year) in page_years


def _source_signature(source_field: str) -> str:
    return _normalize_text(source_field)


def apply_template_validation_rules(
    *,
    metric: Dict[str, Any],
    answer: Any,
    source_fields: List[str],
    source_heading: str,
    source_text: str,
    page_number: int,
    year: Any,
    retrieved_docs: List[Document],
    confidence: float,
    minimum_confidence: float,
    minimum_na_confidence: float,
    used_sources: Dict[Tuple[Any, str], Dict[str, str]],
) -> Tuple[bool, str, Optional[str]]:
    """Validate source evidence against metric definitions and Additional Rules."""
    is_na = str(answer or "").upper() in {"N/A", "NA", "NONE", "NULL", ""}
    required_confidence = minimum_na_confidence if is_na else minimum_confidence
    if confidence < required_confidence:
        return False, "confidence below configured threshold", None

    if page_number < 0 or not _page_supports_year(page_number, year, retrieved_docs):
        return (
            False,
            "source page is missing, unretrieved, or inconsistent "
            "with the requested year",
            None,
        )

    evidence = " ".join(source_fields + [source_heading, source_text]).strip()
    relevance_parts = source_fields + [source_heading]
    if not source_fields:
        relevance_parts.append(source_text)
    relevance_evidence = " ".join(relevance_parts)
    exclusion_evidence = (
        " ".join(source_fields + [source_heading])
        if source_fields else source_text
    )
    if not evidence:
        return False, "source evidence is empty", None

    relevance = _evidence_relevance_score(metric, relevance_evidence)
    relevance_threshold = _safe_float(metric.get("minimum_evidence_relevance"), 0.08)
    if relevance < relevance_threshold:
        return False, f"source relevance score too low ({relevance:.3f})", None

    if _evidence_violates_exclusions(metric, exclusion_evidence):
        return False, "source line matches an exclusion in Additional Rules", None

    formula_note = None
    if not is_na:
        if not _amount_is_supported(answer, source_fields):
            return False, "answer amount is not present in source_fields", None
        answer, formula_note = apply_template_sign_conventions(
            answer,
            metric,
            str(metric.get("general_rules") or ""),
        )
    elif not (source_fields or source_text):
        return False, "N/A result has no supporting absence evidence", None

    worksheet = str(metric.get("worksheet") or "")
    source_key = (year, _normalize_name(worksheet))
    assigned_sources = used_sources.setdefault(source_key, {})
    signatures = [
        _source_signature(field)
        for field in source_fields
        if _source_signature(field)
    ]
    for signature in signatures:
        existing_metric = assigned_sources.get(signature)
        if (
            existing_metric
            and existing_metric != _normalize_name(metric.get("variable"))
        ):
            return False, f"source line already assigned to {existing_metric}", None

    return True, str(answer), formula_note


def _apply_match(
    *,
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
    used_sources: Dict[Tuple[Any, str], Dict[str, str]],
    minimum_confidence: float,
    minimum_na_confidence: float,
    general_rules: str,
) -> bool:
    variable = _normalize_name(metric.get("variable"))
    worksheet = _normalize_name(metric.get("worksheet"))
    year = _resolve_year(getattr(match, "year", None), years)
    if year not in answers_by_year:
        return False
    if _normalize_name(getattr(match, "variable", None)) != variable:
        return False
    if _normalize_name(getattr(match, "worksheet", None)) != worksheet:
        return False

    raw_answer = normalize_answer_sign(str(getattr(match, "answer", "") or "").strip())
    source_fields = _format_source_fields(getattr(match, "source_fields", None))
    source_text = str(getattr(match, "source_text", None) or "").strip()
    source_heading = str(getattr(match, "source_heading", None) or "").strip()
    page_number = _safe_int(getattr(match, "page_number", -1))
    confidence = _safe_float(getattr(match, "confidence", 0.0))

    metric_for_validation = dict(metric)
    metric_for_validation["general_rules"] = general_rules
    accepted, value_or_reason, formula_note = apply_template_validation_rules(
        metric=metric_for_validation,
        answer=raw_answer,
        source_fields=source_fields,
        source_heading=source_heading,
        source_text=source_text,
        page_number=page_number,
        year=year,
        retrieved_docs=retrieved_docs,
        confidence=confidence,
        minimum_confidence=minimum_confidence,
        minimum_na_confidence=minimum_na_confidence,
        used_sources=used_sources,
    )
    if not accepted:
        logger.info(
            "Rejected %s (%s): %s",
            metric.get("variable"), year, value_or_reason,
        )
        return False

    target = next(
        (
            item for item in answers_by_year[year]
            if _normalize_name(item.get("variable")) == variable
            and _normalize_name(item.get("worksheet")) == worksheet
            and item.get("rag_extracted") != "Yes"
        ),
        None,
    )
    if target is None:
        return False

    source_key = (year, worksheet)
    assigned_sources = used_sources.setdefault(source_key, {})
    for field in source_fields:
        signature = _source_signature(field)
        if signature:
            assigned_sources[signature] = variable

    target.update(
        {
            "answer": value_or_reason,
            "confidence": confidence,
            "page_number": page_number,
            "source_fields": source_fields,
            "source_heading": source_heading or None,
            "source_text": source_text or None,
            "source_link": _safe_hyperlink(page_number, source_link),
            "formula": formula_note or metric.get("formula"),
            "rag_extracted": "Yes",
            "retrieved_chunks": [
                {
                    "page_number": _safe_int((doc.metadata or {}).get("page_number")),
                    "content": doc.page_content,
                }
                for doc in retrieved_docs
            ],
        }
    )
    return True


def _is_calculated_metric(metric: Dict[str, Any]) -> bool:
    explicit_flag = metric.get("is_calculated")
    if isinstance(explicit_flag, bool):
        return explicit_flag

    calculation_type = _normalize_name(metric.get("calculation_type"))
    if calculation_type in {"calculated", "subtotal", "formula", "calculation"}:
        return True

    if _CALCULATED_RULE_RE.search(_get_metric_rules(metric)):
        return True

    formula = str(
        metric.get("formula") or metric.get("calculation_formula") or ""
    ).strip()
    return formula not in {"", "-", "None", "null", "N/A"}


def _formula_expression(metric: Dict[str, Any]) -> Optional[str]:
    structured_formula = str(metric.get("calculation_formula") or "").strip()
    if structured_formula:
        return structured_formula.lstrip("=").strip()

    rules = _get_metric_rules(metric)
    match = _FORMULA_RULE_RE.search(rules)
    if match:
        expression = match.group(1).strip().rstrip(". ")
        if expression:
            return expression

    formula = str(metric.get("formula") or "").strip()
    if formula and formula not in {"-", "None", "null"}:
        return formula.lstrip("=").strip()
    return None


def identify_calculated_metrics(
    metrics: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split calculation-only rows from extraction rows using template rules."""
    calculated, extractable = [], []
    for metric in metrics:
        (calculated if _is_calculated_metric(metric) else extractable).append(metric)
    return calculated, extractable


def _parse_template_formula(
    expression: str,
    worksheet_metrics: List[Dict[str, Any]],
) -> Optional[Tuple[ast.Expression, Dict[str, str]]]:
    normalized = unicodedata.normalize("NFKC", expression).casefold()
    normalized = normalized.replace("–", "-").replace("—", "-")
    normalized = normalized.replace("×", "*").replace("÷", "/")
    aliases: Dict[str, str] = {}

    metric_names = sorted(
        {
            _normalize_name(metric.get("variable"))
            for metric in worksheet_metrics
            if _normalize_name(metric.get("variable"))
        },
        key=len,
        reverse=True,
    )
    for index, name in enumerate(metric_names):
        alias = f"component_{index}"
        pattern = re.compile(
            rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])",
            re.IGNORECASE,
        )
        normalized, count = pattern.subn(alias, normalized)
        if count:
            aliases[alias] = name

    if not aliases:
        return None

    normalized = re.sub(r"\s+", " ", normalized).strip().rstrip(".")
    normalized = re.sub(r"\bplus\b", "+", normalized)
    normalized = re.sub(r"\bminus\b", "-", normalized)

    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return None

    allowed_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Constant,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            return None
        if isinstance(node, ast.Name) and node.id not in aliases:
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return None
    return tree, aliases


def _eval_template_formula(node: ast.AST, values: Dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_template_formula(node.body, values)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp):
        value = _eval_template_formula(node.operand, values)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left = _eval_template_formula(node.left, values)
        right = _eval_template_formula(node.right, values)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero in template formula")
            return left / right
    raise ValueError("Unsupported operation in template formula")


def _verified_na_can_be_zero(metric: Dict[str, Any]) -> bool:
    rules = _get_metric_rules(metric)
    patterns = (
        r"verified\s+N/?A\s+(?:optional\s+)?components?\s+may\s+contribute\s+zero",
        r"verified\s+N/?A.{0,120}\bzero\b",
        r"treat\s+a\s+component\s+as\s+zero\s+only\s+when.{0,160}verified\s+as\s+N/?A",
    )
    return any(
        re.search(pattern, rules, re.IGNORECASE | re.DOTALL)
        for pattern in patterns
    )


def _build_formula_specs(
    worksheet_metrics: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    specs = {}
    for metric in worksheet_metrics:
        if not _is_calculated_metric(metric):
            continue
        expression = _formula_expression(metric)
        if not expression:
            continue
        parsed = _parse_template_formula(expression, worksheet_metrics)
        if not parsed:
            continue
        tree, aliases = parsed
        specs[_normalize_name(metric.get("variable"))] = {
            "expression": expression,
            "tree": tree,
            "aliases": aliases,
            "variable": metric.get("variable"),
            "allow_verified_na_zero": _verified_na_can_be_zero(metric),
        }
    return specs


def calculate_template_metrics(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metrics: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    """Calculate rows from template Additional Rules or Formula fields."""
    metrics_by_worksheet: Dict[str, List[Dict[str, Any]]] = {}
    for metric in metrics:
        worksheet_key = _normalize_name(metric.get("worksheet"))
        metrics_by_worksheet.setdefault(worksheet_key, []).append(metric)

    for worksheet_key, worksheet_metrics in metrics_by_worksheet.items():
        calculated_metrics, _ = identify_calculated_metrics(worksheet_metrics)
        specs = _build_formula_specs(worksheet_metrics)
        metric_by_name = {
            _normalize_name(metric.get("variable")): metric
            for metric in worksheet_metrics
        }

        for metric in calculated_metrics:
            metric_key = _normalize_name(metric.get("variable"))
            if metric_key not in specs:
                errors.append(
                    f"{metric.get('variable')}: calculation is declared in "
                    "Additional Rules, "
                    "but its formula could not be parsed."
                )

        for year, items in answers_by_year.items():
            by_name = {
                _normalize_name(item.get("variable")): item
                for item in items
                if _normalize_name(item.get("worksheet")) == worksheet_key
            }
            pending = set(specs)

            while pending:
                progressed = False
                for target_key in tuple(pending):
                    spec = specs[target_key]
                    component_values: Dict[str, float] = {}
                    component_notes = []
                    unresolved = []

                    for alias, component_key in spec["aliases"].items():
                        component = by_name.get(component_key)
                        component_label = metric_by_name.get(
                            component_key, {}
                        ).get("variable", component_key)
                        if component is None:
                            unresolved.append(component_label)
                            continue

                        answer = component.get("answer")
                        is_na = str(answer or "").upper() in {
                            "N/A", "NA", "NONE", "NULL", ""
                        }
                        if is_na:
                            if (
                                component.get("rag_extracted") == "Yes"
                                and spec["allow_verified_na_zero"]
                            ):
                                component_values[alias] = 0.0
                                component_notes.append(
                                    f"{component_label}=verified N/A (0)"
                                )
                            else:
                                unresolved.append(component_label)
                            continue

                        number = _signed_number(answer)
                        if number is None:
                            unresolved.append(component_label)
                        else:
                            component_values[alias] = number
                            component_notes.append(
                                f"{component_label}={_format_signed(number)}"
                            )

                    target = by_name.get(target_key)
                    if target is None:
                        pending.remove(target_key)
                        progressed = True
                        continue
                    if unresolved:
                        continue

                    try:
                        result = _eval_template_formula(spec["tree"], component_values)
                    except (KeyError, ValueError, ZeroDivisionError) as exc:
                        errors.append(
                            f"{spec['variable']} ({year}) calculation failed: {exc}"
                        )
                        pending.remove(target_key)
                        progressed = True
                        continue

                    answer = _format_signed(result)
                    target.update(
                        {
                            "answer": answer,
                            "confidence": 1.0,
                            "page_number": -1,
                            "source_fields": [],
                            "source_heading": "Calculated from template formula",
                            "source_text": " | ".join(component_notes),
                            "source_link": "N/A",
                            "formula": f"{spec['expression']} = {answer}",
                            "rag_extracted": "Yes",
                            "calculation_status": "Calculated",
                        }
                    )
                    pending.remove(target_key)
                    progressed = True
                    errors.append(
                        f"{spec['variable']} ({year}) calculated "
                        f"from template: {answer}"
                    )

                if not progressed:
                    break

            for target_key in pending:
                target = by_name.get(target_key)
                spec = specs[target_key]
                unresolved_names = []
                for component_key in spec["aliases"].values():
                    component = by_name.get(component_key)
                    if component is None or (
                        str(component.get("answer") or "").upper()
                        in {"N/A", "NA", "NONE", "NULL", ""}
                        and component.get("rag_extracted") != "Yes"
                    ):
                        unresolved_names.append(
                            metric_by_name.get(component_key, {}).get(
                                "variable", component_key
                            )
                        )
                if target is not None:
                    target.update(
                        {
                            "answer": "N/A",
                            "confidence": 0.0,
                            "rag_extracted": "No",
                            "calculation_status": "Incomplete",
                            "formula": (
                                "INCOMPLETE: unresolved components: "
                                + ", ".join(map(str, unresolved_names))
                            ),
                        }
                    )
                    errors.append(
                        f"{spec['variable']} ({year}) not calculated; "
                        f"unresolved: {', '.join(map(str, unresolved_names))}"
                    )


def apply_template_reconciliation_rules(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metrics: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    """Apply optional explicit reconciliation formulas declared by the template.

    A row must contain 'Reconciliation Formula:' in Additional Rules. No metric names
    or pairwise reconciliation cases are maintained in Python.
    """
    reconciliation_pattern = re.compile(
        r"\breconciliation\s+formula\s*:\s*(.+?)"
        r"(?=\.\s+(?:Use|Treat|Do|Exclude|Verified|Retain|If|When)\b|$)",
        re.IGNORECASE | re.DOTALL,
    )
    for metric in metrics:
        match = reconciliation_pattern.search(_get_metric_rules(metric))
        if not match:
            continue
        expression = match.group(1).strip().rstrip(". ")
        parsed = _parse_template_formula(expression, metrics)
        if not parsed:
            errors.append(
                f"{metric.get('variable')}: reconciliation formula could not be parsed."
            )
            continue
        tree, aliases = parsed
        target_key = _normalize_name(metric.get("variable"))
        for year, items in answers_by_year.items():
            by_name = {
                _normalize_name(item.get("variable")): item
                for item in items
                if (
                    _normalize_name(item.get("worksheet"))
                    == _normalize_name(metric.get("worksheet"))
                )
            }
            values, unresolved = {}, []
            for alias, component_key in aliases.items():
                component = by_name.get(component_key)
                number = _signed_number(component.get("answer")) if component else None
                if number is None:
                    unresolved.append(component_key)
                else:
                    values[alias] = number
            target = by_name.get(target_key)
            if target is None or unresolved:
                continue
            try:
                result = _eval_template_formula(tree, values)
            except (KeyError, ValueError, ZeroDivisionError) as exc:
                errors.append(
                    f"{metric.get('variable')} ({year}) reconciliation failed: {exc}"
                )
                continue
            target["answer"] = _format_signed(result)
            target["formula"] = (
                f"Reconciliation: {expression} = {_format_signed(result)}"
            )
            errors.append(
                f"{metric.get('variable')} ({year}) reconciled "
                "from template instructions."
            )


def _build_deterministic_llm(settings: Any):
    base_llm = create_llm(azure_deployment=settings.rag_llm_model, top_p=1.0)
    try:
        return base_llm.bind(temperature=0.0, seed=42)
    except Exception:
        return base_llm.bind(temperature=0.0)


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    used_sources: Dict[Tuple[Any, str], Dict[str, str]],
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
    retriever = vectorstore.as_retriever(search_kwargs={"k": retrieve_k})
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_model = settings.rag_rerank_model
    weights = (
        float(getattr(settings, "rag_rerank_w_semantic", 0.45)),
        float(getattr(settings, "rag_rerank_w_table", 0.25)),
        float(getattr(settings, "rag_rerank_w_label", 0.20)),
        float(getattr(settings, "rag_rerank_w_section", 0.10)),
    )
    min_confidence = float(getattr(settings, "rag_context_min_confidence", 0.85))
    min_na_confidence = float(getattr(settings, "rag_na_min_confidence", 0.85))

    for metric in metrics:
        variable = metric.get("variable")
        worksheet = str(metric.get("worksheet") or "")
        query = build_metric_retrieval_query(metric)
        prompt_data = _prompt_rules_for_metric(metric, template_data)
        general_rules = "\n".join(
            str(item.get("additional_rules") or "")
            for item in prompt_data
            if item.get("rule_type") == "general"
        )
        metric_for_prompt = dict(metric)
        if metric.get("remarks"):
            metric_for_prompt["description"] = " | ".join(
                value
                for value in (
                    str(metric.get("description") or ""),
                    str(metric.get("remarks") or ""),
                )
                if value
            )
        metric_prompt = get_user_prompt([{
            "worksheet": worksheet,
            "variable": variable,
            "description": metric_for_prompt.get("description"),
            "formula": None,
        }])

        try:
            retrieved_docs = retriever.invoke(query)
            if do_rerank:
                context_docs = identify_relevant_statement_documents(
                    retrieved_docs,
                    primary_docs,
                    query,
                    metric,
                    rerank_model,
                    rerank_top_n,
                    weights,
                    use_cross_encoder=do_rerank,
                )
            else:
                context_docs = identify_relevant_statement_documents(
                    retrieved_docs,
                    primary_docs,
                    query,
                    metric,
                    rerank_model,
                    rerank_top_n,
                    (0.0, 0.45, 0.45, 0.10),
                    use_cross_encoder=False,
                )

            if not context_docs:
                errors.append(f"{variable}: no relevant report context retrieved.")
                continue

            context = "\n\n".join(
                f"[Page {_safe_int((doc.metadata or {}).get('page_number'), '?')}]\n"
                f"{doc.page_content}"
                for doc in context_docs
            )
            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
                min_confidence,
            )
            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(
                        user_prompt=metric_prompt,
                        years=years,
                        context=context,
                        excel_data=prompt_data,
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
                    retrieved_docs=context_docs,
                    source_link=source_link,
                    used_sources=used_sources,
                    minimum_confidence=min_confidence,
                    minimum_na_confidence=min_na_confidence,
                    general_rules=general_rules,
                )
        except Exception as exc:
            errors.append(f"RAG recovery metric '{variable}' error: {exc}")
            logger.exception("RAG recovery failed for metric '%s'", variable)


def _metric_is_missing(
    metric: Dict[str, Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> bool:
    variable = _normalize_name(metric.get("variable"))
    worksheet = _normalize_name(metric.get("worksheet"))
    matches = [
        item
        for items in answers_by_year.values()
        for item in items
        if _normalize_name(item.get("variable")) == variable
        and _normalize_name(item.get("worksheet")) == worksheet
    ]
    return bool(matches) and any(
        item.get("rag_extracted") != "Yes"
        for item in matches
    )


def rag_recovery(state: FinancialGraphState) -> dict:
    template_data = list(state.get("excel_data", []) or [])
    errors = list(state.get("errors", []) or [])

    if not template_data:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["RAG recovery skipped: no template metrics found."],
            "use_rag": False,
        }

    if TEST_WORKSHEET:
        worksheet_key = _normalize_name(TEST_WORKSHEET)
        template_data = [
            item for item in template_data
            if _normalize_name(item.get("worksheet")) == worksheet_key
        ]

    metrics = [
        item for item in template_data
        if item.get("variable")
        and _normalize_name(item.get("variable"))
        not in {"table_name", "table_description"}
        and item.get("rule_type") != "general"
    ]
    metrics.sort(
        key=lambda item: (
            _normalize_name(item.get("worksheet")),
            _safe_int(item.get("row_id"), 0),
            _normalize_name(item.get("variable")),
        )
    )

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: (_page_number(page), _page_text(page)),
    )
    selected_pages = _filter_consolidated_pages(selected_pages)

    calculated_metrics, extraction_metrics = identify_calculated_metrics(metrics)

    if not metrics:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "RAG recovery skipped: no extractable template metrics found."
            ],
            "use_rag": False,
        }

    if not selected_pages:
        empty = [_empty_answer(metric) for metric in metrics]
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["RAG recovery skipped: no selected pages."],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]
    answers_by_year: Dict[Any, List[Dict[str, Any]]] = {
        year: [_empty_answer(metric) for metric in metrics]
        for year in years
    }
    used_sources: Dict[Tuple[Any, str], Dict[str, str]] = {}

    settings = get_settings()
    source_link = (
        str(getattr(settings, "sharepoint_link", "") or "")
        + str(state.get("pdf_file_name", "")).replace(" ", "%20")
    )
    chunk_size = max(_safe_int(getattr(settings, "rag_chunk_size", 2000), 2000), 200)
    chunk_overlap = max(_safe_int(getattr(settings, "rag_chunk_overlap", 200), 200), 0)
    top_k = max(_safe_int(getattr(settings, "rag_similarity_top_k", 10), 10), 1)
    retrieve_multiplier = max(
        _safe_int(getattr(settings, "rag_retrieve_multiplier", 1), 1),
        1,
    )
    retrieve_k = max(top_k * retrieve_multiplier, 20)
    page_char_limit = max(
        _safe_int(getattr(settings, "rag_page_char_limit", 4000), 4000),
        chunk_size,
    )
    rerank_top_n = max(_safe_int(getattr(settings, "rag_rerank_top_n", 8), 8), 1)

    if extraction_metrics:
        try:
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
            if not endpoint:
                raise EnvironmentError("AZURE_OPENAI_ENDPOINT is not configured")
            embedding_model = AzureOpenAIEmbeddings(
                azure_deployment=settings.rag_embedding_model,
                azure_endpoint=endpoint,
                api_version=os.environ.get(
                    "AZURE_OPENAI_API_VERSION",
                    settings.azure_openai_api_version,
                ),
            )
            primary_docs = identify_primary_statement_documents(selected_pages)
            primary_page_numbers = {
                _safe_int((doc.metadata or {}).get("page_number"))
                for doc in primary_docs
            }
            vectorstore = _build_inmemory_index(
                selected_pages,
                embedding_model,
                chunk_size,
                chunk_overlap,
                page_char_limit,
                primary_page_numbers,
            )
            if vectorstore is None:
                raise ValueError("No eligible report pages available for indexing")
        except Exception as exc:
            logger.exception("Failed to initialize RAG retrieval index")
            return {
                "errors": errors + [f"Failed to build RAG index: {exc}"],
                "use_rag": False,
            }

        llm = _build_deterministic_llm(settings)
        structured_llm = (
            llm.with_structured_output(MultiYearExtractionResponse)
            .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
        )

        _extract_metric_pass(
            metrics=extraction_metrics,
            years=years,
            answers_by_year=answers_by_year,
            used_sources=used_sources,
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

        missing_metrics = [
            metric for metric in extraction_metrics
            if _metric_is_missing(metric, answers_by_year)
        ]
        if missing_metrics:
            _extract_metric_pass(
                metrics=missing_metrics,
                years=years,
                answers_by_year=answers_by_year,
                used_sources=used_sources,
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

    apply_template_reconciliation_rules(answers_by_year, metrics, errors)
    calculate_template_metrics(answers_by_year, metrics, errors)

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": bool(extraction_metrics),
        "rag_collection_name": "in-memory-chroma" if extraction_metrics else None,
    }

```
