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
from typing import Any, Dict, List, Optional, Tuple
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
    r"(?<![\w])(?:\()?[-+]?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?(?:\))?"
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2})",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?)\b|[€$]\s*['’]?000",
    re.IGNORECASE,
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
_PRIMARY_STATEMENT_TITLE_RE = re.compile(
    r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|balance\s+sheets?)\b",
    re.IGNORECASE,
)
_CALCULATED_RULE_RE = re.compile(
    r"\bcalculated\b.*\bdo\s+not\s+extract\b",
    re.IGNORECASE | re.DOTALL,
)
_FORMULA_RULE_RE = re.compile(
    r"\bformula\s*:\s*(.+?)(?=\.\s+(?:Use|Treat|Do|Exclude|A verified|Verified|Retain|This|If|When)\b|$)",
    re.IGNORECASE | re.DOTALL,
)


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
        page.get("text") or page.get("content") or page.get("page_content") or ""
    )


def _page_number(page: Dict[str, Any]) -> int:
    value = page.get("page_number")
    if value is None:
        value = page.get("page")
    return _safe_int(value)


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


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    page = _safe_int(page_number)
    return build_hyperlink(page, source_link) if page >= 0 else "N/A"


def _signed_number(value: Any) -> Optional[float]:
    text = str(value or "").strip().replace(",", "")
    if not text or text.upper() in {"N/A", "NA", "NONE", "NULL"}:
        return None

    negative = (text.startswith("(") and text.endswith(")")) or text.startswith("-")
    try:
        number = float(text.strip("() +-"))
    except ValueError:
        return None

    return -abs(number) if negative else number


def _format_signed(value: float) -> str:
    return f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"


def _as_text_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    else:
        try:
            values = list(value)
        except TypeError:
            values = [value]
    return [str(item).strip() for item in values if str(item).strip()]


def _format_source_fields(raw_fields: Any, answer: str) -> List[str]:
    fields = _as_text_list(raw_fields)
    clean_answer = str(answer or "").strip().strip("()-")

    if len(fields) != 1 or not clean_answer or clean_answer.upper() in {"N/A", "NA", "NONE"}:
        return fields

    field = fields[0]
    if re.search(r"[–—]\s*[-(]?\d|\s-\s[-(]?\d", field):
        return fields
    return [f"{field} – {clean_answer}"]


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1800]
    return bool(
        _COMPANY_STATEMENT_RE.search(head)
        and not _CONSOLIDATED_HINT_RE.search(head)
    )


def _filter_consolidated_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    has_consolidated = any(
        _CONSOLIDATED_HINT_RE.search(_page_text(page)[:1800])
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
        if (
            _COMPANY_SECTION_START_RE.search(head)
            and not _CONSOLIDATED_HINT_RE.search(head)
        ):
            in_company_section = True
        if not in_company_section and not _is_company_statement_text(text):
            filtered.append(page)

    return filtered


def _primary_statement_docs(pages: List[Dict[str, Any]]) -> List[Document]:
    documents, seen_pages = [], set()

    for page in pages:
        text = _page_text(page)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        page_number = _page_number(page)

        if (
            len(lines) < 2
            or not _PRIMARY_STATEMENT_TITLE_RE.match(lines[0])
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
) -> Optional[Chroma]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    documents = []

    for page in selected_pages:
        text = _page_text(page)
        if not text.strip() or _is_company_statement_text(text):
            continue

        metadata = {
            "page_number": _page_number(page),
            "categories": ",".join(map(str, page.get("categories") or []))
            if isinstance(page.get("categories"), list)
            else str(page.get("categories") or ""),
        }

        if len(text) <= page_char_limit:
            documents.append(Document(page_content=text, metadata=metadata))
        else:
            documents.extend(
                splitter.create_documents([text], metadatas=[metadata])
            )

    if not documents:
        return None

    return Chroma.from_documents(
        documents,
        embedding_model,
        ids=[f"doc_{index:06d}" for index in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _metric_query_text(metric: Dict[str, Any]) -> str:
    parts = [
        metric.get("variable"),
        metric.get("description"),
        metric.get("remarks"),
        metric.get("additional_rules"),
    ]
    return re.sub(
        r"\s+",
        " ",
        " ".join(str(part).strip() for part in parts if part),
    )[:1800].strip()


def _metric_label_terms(metric: Dict[str, Any]) -> List[str]:
    label_text = " ".join(
        str(metric.get(key) or "")
        for key in ("variable", "description", "remarks")
    )
    return list(dict.fromkeys(
        token for token in re.findall(r"[a-z0-9][a-z0-9&'/-]{2,}", _normalize_text(label_text))
    ))


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    return _metric_query_text(metric)


def _table_structure_score(text: str) -> float:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return 0.0

    numeric_lines = sum(bool(_NUMBER_RE.search(line)) for line in lines)
    multi_number_lines = sum(
        len(_NUMBER_RE.findall(line)) >= 2 for line in lines
    )
    density = numeric_lines / len(lines)
    multi_density = multi_number_lines / len(lines)
    year_score = min(len(_YEAR_RE.findall(text)) / 3, 1.0)
    unit_score = float(bool(_UNIT_RE.search(text)))
    heading_score = float(bool(_TABLE_HINT_RE.search(text)))

    score = (
        0.35 * min(density / 0.25, 1.0)
        + 0.25 * min(multi_density / 0.15, 1.0)
        + 0.20 * year_score
        + 0.10 * unit_score
        + 0.10 * heading_score
    )
    return float(min(score, 1.0))


def _label_match_score(text: str, labels: List[str]) -> float:
    if not labels:
        return 0.0
    normalized = _normalize_text(text)
    hits = sum(term in normalized for term in labels)
    return hits / len(labels)


@lru_cache(maxsize=2)
def _reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _cross_encoder_scores(
    docs: List[Document],
    query: str,
    model_name: str,
) -> List[float]:
    if not docs:
        return []
    try:
        scores = _reranker(model_name).predict(
            [(query, doc.page_content) for doc in docs]
        )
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
) -> List[Document]:
    docs = [
        doc for doc in docs
        if not _is_company_statement_text(doc.page_content or "")
    ]
    if not docs:
        return []

    semantic_scores = _minmax(
        _cross_encoder_scores(docs, query, model_name)
    )
    labels = _metric_label_terms(metric)
    scored = []

    for index, doc in enumerate(docs):
        text = doc.page_content or ""
        primary_score = float(
            bool((doc.metadata or {}).get("is_primary"))
            or bool(_CONSOLIDATED_HINT_RE.search(text[:1000]))
        )
        score = (
            w_semantic * semantic_scores[index]
            + w_table * _table_structure_score(text)
            + w_label * _label_match_score(text, labels)
            + w_primary * primary_score
        )
        page_number = _safe_int((doc.metadata or {}).get("page_number"))
        scored.append((score, page_number, doc))

    scored.sort(
        key=lambda item: (
            -round(item[0], 5),
            item[1],
            item[2].page_content or "",
        )
    )
    return [doc for _, _, doc in scored[:top_n]]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
    minimum_confidence: float,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        entries = []
        for item in items:
            if (
                _normalize_name(item.get("worksheet")) != _normalize_name(worksheet)
                or item.get("rag_extracted") != "Yes"
                or str(item.get("answer") or "").upper() in {"N/A", "NA", "NONE", "NULL"}
            ):
                continue

            confidence = _safe_float(item.get("confidence"))
            if confidence < minimum_confidence:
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
    return next(
        (year for year in years if str(year).strip() == normalized),
        None,
    )


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    variable = _normalize_name(metric.get("variable"))
    worksheet = _normalize_name(metric.get("worksheet"))
    year = _resolve_year(getattr(match, "year", None), years)

    if year not in answers_by_year:
        return
    if _normalize_name(getattr(match, "variable", None)) != variable:
        return
    if _normalize_name(getattr(match, "worksheet", None)) != worksheet:
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )
    is_na = str(answer).upper() in {"N/A", "NA", "", "NONE", "NULL"}
    source_fields = _as_text_list(getattr(match, "source_fields", None))
    source_text = str(getattr(match, "source_text", None) or "").strip()
    page_number = _safe_int(getattr(match, "page_number", -1))

    # Both positive extractions and verified N/A results require source evidence.
    if not source_fields and not source_text:
        return

    confidence = _safe_float(getattr(match, "confidence", 0.0))
    chunks = [
        {
            "page_number": _safe_int((doc.metadata or {}).get("page_number")),
            "content": doc.page_content,
        }
        for doc in retrieved_docs
    ]

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable")) == variable
            and _normalize_name(item.get("worksheet")) == worksheet
            and item.get("rag_extracted") != "Yes"
        ):
            item.update(
                {
                    "answer": "N/A" if is_na else answer,
                    "confidence": confidence,
                    "source_fields": _format_source_fields(source_fields, str(answer)),
                    "source_heading": getattr(match, "source_heading", None),
                    "source_text": source_text or None,
                    "page_number": page_number,
                    "formula": metric.get("formula"),
                    "source_link": _safe_hyperlink(page_number, source_link),
                    "rag_extracted": "Yes",
                    "retrieved_chunks": chunks,
                }
            )
            break


def _is_calculated_metric(metric: Dict[str, Any]) -> bool:
    rules = str(metric.get("additional_rules") or "")
    formula_value = str(metric.get("formula") or "").strip()
    has_formula_value = formula_value not in {"", "-", "None", "null"}
    has_rule_formula = bool(re.search(r"\bformula\s*:", rules, re.IGNORECASE))
    return bool(
        _CALCULATED_RULE_RE.search(rules)
        or has_rule_formula
        or has_formula_value
    )


def _formula_expression(metric: Dict[str, Any]) -> Optional[str]:
    rules = str(metric.get("additional_rules") or "")
    match = _FORMULA_RULE_RE.search(rules)
    if match:
        expression = match.group(1).strip().rstrip(".")
        if expression:
            return expression

    formula = str(metric.get("formula") or "").strip()
    if formula and formula not in {"-", "None", "null"}:
        return formula.lstrip("=").strip()

    return None


def _parse_template_formula(
    expression: str,
    worksheet_metrics: List[Dict[str, Any]],
) -> Optional[Tuple[ast.Expression, Dict[str, str]]]:
    normalized = _normalize_text(expression)
    aliases: Dict[str, str] = {}

    names = sorted(
        {
            _normalize_name(metric.get("variable"))
            for metric in worksheet_metrics
            if _normalize_name(metric.get("variable"))
        },
        key=len,
        reverse=True,
    )

    for index, name in enumerate(names):
        alias = f"component_{index}"
        pattern = re.compile(
            rf"(?<![\w]){re.escape(name)}(?![\w])",
            re.IGNORECASE,
        )
        normalized, count = pattern.subn(alias, normalized)
        if count:
            aliases[alias] = name

    if not aliases:
        return None

    # Template subtotal formulas are additive expressions; arithmetic is evaluated safely.
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return None

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Name,
        ast.Load,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.USub,
        ast.UAdd,
        ast.Constant,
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
        if parsed:
            tree, aliases = parsed
            specs[_normalize_name(metric.get("variable"))] = {
                "expression": expression,
                "tree": tree,
                "aliases": aliases,
                "variable": metric.get("variable"),
            }

    return specs


def _calculate_template_metrics(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metrics: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    metrics_by_worksheet: Dict[str, List[Dict[str, Any]]] = {}
    for metric in metrics:
        worksheet = _normalize_name(metric.get("worksheet"))
        metrics_by_worksheet.setdefault(worksheet, []).append(metric)

    for worksheet, worksheet_metrics in metrics_by_worksheet.items():
        specs = _build_formula_specs(worksheet_metrics)
        calculated_metrics = [
            metric for metric in worksheet_metrics
            if _is_calculated_metric(metric)
        ]
        metric_by_name = {
            _normalize_name(metric.get("variable")): metric
            for metric in worksheet_metrics
        }

        for metric in calculated_metrics:
            key = _normalize_name(metric.get("variable"))
            if key not in specs:
                errors.append(
                    f"{metric.get('variable')}: calculation rule exists, "
                    "but no supported component formula could be parsed."
                )

        for year, items in answers_by_year.items():
            answer_by_name = {
                _normalize_name(item.get("variable")): item
                for item in items
                if _normalize_name(item.get("worksheet")) == worksheet
            }
            pending = {
                _normalize_name(metric.get("variable"))
                for metric in calculated_metrics
                if _normalize_name(metric.get("variable")) in specs
            }

            while pending:
                progressed = False

                for target_key in tuple(pending):
                    spec = specs[target_key]
                    component_values: Dict[str, float] = {}
                    unresolved = []

                    for alias, component_key in spec["aliases"].items():
                        component = answer_by_name.get(component_key)
                        if component is None:
                            unresolved.append(component_key)
                            continue

                        answer = component.get("answer")
                        is_na = str(answer or "").upper() in {
                            "N/A", "NA", "NONE", "NULL", ""
                        }

                        if is_na:
                            if component.get("rag_extracted") == "Yes":
                                component_values[alias] = 0.0
                            else:
                                unresolved.append(component_key)
                            continue

                        number = _signed_number(answer)
                        if number is None:
                            unresolved.append(component_key)
                        else:
                            component_values[alias] = number

                    target = answer_by_name.get(target_key)
                    if target is None:
                        pending.remove(target_key)
                        progressed = True
                        continue

                    if unresolved:
                        continue

                    try:
                        result = _eval_template_formula(
                            spec["tree"],
                            component_values,
                        )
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
                            "source_heading": None,
                            "source_text": None,
                            "source_link": "N/A",
                            "formula": f"{spec['expression']} = {answer}",
                            "rag_extracted": "Yes",
                        }
                    )
                    pending.remove(target_key)
                    progressed = True
                    errors.append(
                        f"{spec['variable']} ({year}) calculated from template: {answer}"
                    )

                if not progressed:
                    break

            for target_key in pending:
                target = answer_by_name.get(target_key)
                spec = specs[target_key]
                unresolved_names = []

                for component_key in spec["aliases"].values():
                    component = answer_by_name.get(component_key)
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


def _prompt_rules_for_metric(
    metric: Dict[str, Any],
    template_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    worksheet = _normalize_name(metric.get("worksheet"))
    variable = _normalize_name(metric.get("variable"))
    general_rules = [
        item for item in template_data
        if _normalize_name(item.get("worksheet")) == worksheet
        and item.get("rule_type") == "general"
    ]
    metric_rules = [
        item for item in template_data
        if _normalize_name(item.get("worksheet")) == worksheet
        and _normalize_name(item.get("variable")) == variable
        and item.get("rule_type") != "general"
    ]
    return general_rules + metric_rules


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
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_model = settings.rag_rerank_model
    w_semantic = float(getattr(settings, "rag_rerank_w_semantic", 0.45))
    w_table = float(getattr(settings, "rag_rerank_w_table", 0.25))
    w_label = float(getattr(settings, "rag_rerank_w_label", 0.20))
    w_primary = float(getattr(settings, "rag_rerank_w_section", 0.10))
    min_confidence = float(
        getattr(settings, "rag_context_min_confidence", 0.85)
    )

    for metric in metrics:
        variable = metric.get("variable")
        worksheet = metric.get("worksheet") or ""
        query = _build_retrieval_query(metric)

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = rerank_financial_chunks(
                    docs,
                    query,
                    metric=metric,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                    w_semantic=w_semantic,
                    w_table=w_table,
                    w_label=w_label,
                    w_primary=w_primary,
                )
            else:
                docs = [
                    doc for doc in docs
                    if not _is_company_statement_text(doc.page_content or "")
                ][:rerank_top_n]

            context_docs = []
            seen = set()
            for doc in docs + primary_docs:
                if _is_company_statement_text(doc.page_content or ""):
                    continue
                key = (
                    _safe_int((doc.metadata or {}).get("page_number")),
                    doc.page_content,
                )
                if key in seen:
                    continue
                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', '?')}]\n{doc.page_content}"
                for doc in context_docs
            )
            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
                min_confidence,
            )
            formula_hint = metric.get("formula")
            if str(formula_hint or "").strip() in {"", "-", "None", "null"}:
                formula_hint = None
            metric_prompt = get_user_prompt([{
                "worksheet": worksheet,
                "variable": variable,
                "description": metric.get("description"),
                "formula": formula_hint,
            }])
            prompt_data = _prompt_rules_for_metric(metric, template_data)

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
                )

        except Exception as exc:
            errors.append(
                f"RAG recovery metric '{variable}' error: {exc}"
            )
            logger.exception(
                "RAG recovery failed for metric '%s'",
                variable,
            )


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
    return bool(matches) and all(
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
        template_data = [
            item for item in template_data
            if _normalize_name(item.get("worksheet"))
            == _normalize_name(TEST_WORKSHEET)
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
        key=lambda page: (
            _page_number(page),
            _page_text(page),
        ),
    )
    selected_pages = _filter_consolidated_pages(selected_pages)

    if not metrics:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["RAG recovery skipped: no extractable template metrics found."],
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

    calculated_keys = {
        (
            _normalize_name(metric.get("worksheet")),
            _normalize_name(metric.get("variable")),
        )
        for metric in metrics
        if _is_calculated_metric(metric)
    }
    to_extract = [
        metric for metric in metrics
        if (
            _normalize_name(metric.get("worksheet")),
            _normalize_name(metric.get("variable")),
        ) not in calculated_keys
    ]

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
    rerank_top_n = max(
        _safe_int(getattr(settings, "rag_rerank_top_n", 8), 8),
        1,
    )

    if to_extract:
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
            vectorstore = _build_inmemory_index(
                selected_pages,
                embedding_model,
                chunk_size,
                chunk_overlap,
                page_char_limit,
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
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )
        primary_docs = _primary_statement_docs(selected_pages)

        _extract_metric_pass(
            metrics=to_extract,
            years=years,
            answers_by_year=answers_by_year,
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
            metric for metric in to_extract
            if _metric_is_missing(metric, answers_by_year)
        ]
        if missing_metrics:
            _extract_metric_pass(
                metrics=missing_metrics,
                years=years,
                answers_by_year=answers_by_year,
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

    _calculate_template_metrics(
        answers_by_year,
        metrics,
        errors,
    )

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": bool(to_extract),
        "rag_collection_name": "in-memory-chroma" if to_extract else None,
    }


```
