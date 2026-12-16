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

### RAG_RECOVERY_CONFIG
```python
"""Static configuration used by the RAG recovery node.

Keep retrieval patterns, worksheet mappings, search expansions, and metric
classification collections in this module. Runtime extraction logic belongs
in ``nodes/rag_recovery.py``.
"""

import re


# Set to "Income_Statement" for worksheet testing; use None in production
# when the node should process every worksheet.
TEST_WORKSHEET = "Income_Statement"

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

NUMBER_RE = re.compile(
    r"(?<![\w])"
    r"(?:\(|)?"
    r"\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?"
    r"(?:\)|)?"
)

TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2}"
    r")",
    re.IGNORECASE,
)

UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?|€\s*['']?000|\$\s*['']?000)\b",
    re.IGNORECASE,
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
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)

CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)

WORKSHEET_PRIMARY_TYPES = {
    "Income_Statement": ("income", "profit", "comprehensive income"),
    "Fixed_and_NonCurrent_Assets": ("financial position", "balance sheet"),
    "Current_Assets": ("financial position", "balance sheet"),
    "Net_Worth": ("financial position", "balance sheet", "changes in equity"),
    "Other_Risk_Bearing_Capital": ("financial position", "balance sheet"),
    "Provisions": ("financial position", "balance sheet"),
    "Long_Term_Liabilities": ("financial position", "balance sheet"),
    "Current_Liabilities": ("financial position", "balance sheet"),
    "Off_Balance_Sheet_Liabilities": (),
    "report_metadata": (),
}

QUERY_EXPANSIONS = {
    "3rd party svc's (sub-contr work)": (
        "Contractor costs subcontracted third-party other operating expenses"
    ),
    "pension costs & empl benefit - cash": (
        "Pension costs defined contribution plans employee benefits"
    ),
    "other labour costs": (
        "Social security costs cash-settled share-based compensation employee benefits"
    ),
    "general costs": (
        "Total other operating expenses contractor costs housing IT marketing"
    ),
    "income from other finan assets - cash": (
        "Finance income finance expense central banks"
    ),
    "income from other finan assets- non-cash": (
        "Other financial results fair value re-measurement FVPL"
    ),
    "income tax - cash": "Current income tax expense income taxes breakdown",
    "income tax - non-cash": "Deferred income tax expense income taxes breakdown",
    "forex losses": "Other financial results net foreign exchange gains losses",
    "forex gains": "Other financial results net foreign exchange gains losses",
    "extraordinary losses - cash": (
        "Other financial results fair value re-measurement derivative liability"
    ),
    "number of employees": (
        "Total number of employees in headcount workforce metrics"
    ),
}

DOMAIN_TERMS = {
    "goodwill", "inventory", "inventories", "receivable", "receivables",
    "payable", "payables", "depreciation", "amortisation", "amortization",
    "impairment", "revenue", "turnover", "equity", "cash", "lease",
    "provision", "provisions", "deferred", "subsidiary", "subsidiaries",
    "intangible", "tangible", "liability", "liabilities", "dividend",
    "interest", "salaries", "wages", "pension", "defined", "contribution",
    "share-based", "non-interest", "social", "security", "securities",
    "right-of-use", "headcount", "employees", "contractor", "contractors",
    "subcontracted", "third-party", "bank", "central", "subordinated",
    "guarantee", "guarantees", "commitment", "commitments", "contingency",
    "contingencies", "borrowing", "borrowings", "currency", "auditor",
    "ifrs", "gaap", "exchange", "derivative", "fvpl", "re-measurement",
    "finance", "operating", "expenses", "current", "tax", "taxes",
}

INCOME_STATEMENT_EXPENSE_VARS = {
    "cost of goods sold 1",
    "cost of goods sold 2",
    "cost of goods sold 3",
    "3rd party svc's (sub-contr work)",
    "salaries",
    "pension costs & empl benefit - cash",
    "pension costs & empl benefit - non-cash",
    "share options & assoc costs - non-cash",
    "other labour costs",
    "operating lease payments",
    "operational provisions - cash",
    "operational provisions - non-cash",
    "general costs",
    "non-recurring operational exp - cash",
    "non-recurring operational exp - non-cash",
    "book losses on disposal",
    "depreciation",
    "impairment charges on intangibles",
    "impairment charges on tang fixed assets",
    "impairment charges on financial assets",
    "amortization",
    "amortisation",
    "interest paid - cash",
    "interest paid - non-cash",
    "income tax - cash",
    "income tax - non-cash",
    "other taxes",
    "extraordinary losses - cash",
    "extraordinary losses - non-cash",
    "forex losses",
}


```


### RAG_RECOVERY_NODE
```python
"""RAG recovery node with formula-driven subtotal calculations and audit details.

Calculated Income Statement rows are evaluated from the named components in the
CreditLens template. Unresolved components remain incomplete; only an explicit
N/A returned after extraction review can contribute zero.
"""

import ast
import logging
import math
import os
import re
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4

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
    YEAR_RE,
    NUMBER_RE,
    TABLE_HINT_RE,
    UNIT_RE,
    COMPANY_STATEMENT_RE,
    COMPANY_SECTION_START_RE,
    CONSOLIDATED_HINT_RE,
    WORKSHEET_PRIMARY_TYPES,
    QUERY_EXPANSIONS,
    DOMAIN_TERMS,
    INCOME_STATEMENT_EXPENSE_VARS,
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


_FORMULA_REF_RE = re.compile(r"\{([^{}]+)\}")
_CALCULATED_INCOME_STATEMENT_METRICS = {
    "gross income",
    "sustainable ebitda",
    "ebitda",
    "ebit",
    "ebt",
    "net income before extraordinaries",
    "net income",
    "dividends and adjustments",
}


def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = str(metric_meta.get("formula") or "").strip()
    return bool(_FORMULA_REF_RE.search(formula))


def _is_calculated_subtotal(metric_meta: Dict[str, Any]) -> bool:
    if metric_meta.get("worksheet") != "Income_Statement":
        return False
    variable = _normalize_name(metric_meta.get("variable"))
    return variable in _CALCULATED_INCOME_STATEMENT_METRICS or _has_formula(metric_meta)


def _empty_answer(metric: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "worksheet": metric.get("worksheet"),
        "variable": metric.get("variable"),
        "answer": "N/A",
        "confidence": 0.0,
        "page_number": -1,
        "source_fields": [],
        "formula": metric.get("formula"),
        "calculation_details": None,
        "calculation_display": "",
        "extraction_status": "unresolved",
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
    is_verified_na = str(raw_answer).strip().upper() in {"N/A", "NA", "NONE"}
    if not is_verified_na and not str(raw_answer).strip():
        return

    worksheet = metric.get("worksheet") or ""
    amount_key = "" if is_verified_na else _normalize_amount_key(str(raw_answer))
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
            item["answer"] = "N/A" if is_verified_na else raw_answer
            item["confidence"] = confidence
            item["extraction_status"] = "verified_na" if is_verified_na else "extracted"
            item["source_fields"] = (
                [] if is_verified_na else _format_source_fields(
                    getattr(match, "source_fields", None), str(raw_answer)
                )
            )
            item["source_heading"] = None if is_verified_na else getattr(
                match, "source_heading", None
            )
            item["source_text"] = "" if is_verified_na else (
                getattr(match, "source_text", None) or ""
            )
            item["page_number"] = -1 if is_verified_na else page_number
            item["formula"] = metric.get("formula")
            item["source_link"] = (
                "N/A" if is_verified_na else _safe_hyperlink(page_number, source_link)
            )
            item["rag_extracted"] = "No" if is_verified_na else "Yes"
            item["retrieved_chunks"] = [] if is_verified_na else [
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


def _clear_item(item: Dict[str, Any], extraction_status: str = "unresolved") -> None:
    item["answer"] = "N/A"
    item["page_number"] = -1
    item["source_fields"] = []
    item["source_link"] = "N/A"
    item["source_text"] = None
    item["formula"] = None
    item["extraction_status"] = extraction_status
    item["calculation_details"] = None
    item["calculation_display"] = ""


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
                _clear_item(int_paid_noncash, extraction_status="verified_na")
                errors.append(
                    f"Interest Paid - non-cash ({year}) cleared because Finance expense already nets lease interest"
                )

        # Prevent Income Tax - cash from using total Income taxes when Deferred income tax is separate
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
                _clear_item(forex_gains, extraction_status="verified_na")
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
                    _clear_item(div_item, extraction_status="verified_na")


def _evaluate_formula(formula: str, by_var: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate a template formula using only named metric references and arithmetic."""
    formula = str(formula or "").strip()
    if formula.startswith("="):
        formula = formula[1:].strip()

    references = list(_FORMULA_REF_RE.finditer(formula))
    if not references:
        return {
            "status": "error",
            "formula": formula,
            "components": [],
            "missing_components": [],
            "expression": "",
            "display": "Formula contains no {metric} references.",
            "result": None,
            "message": "Formula contains no {metric} references.",
        }

    components = []
    missing_components = []
    symbols = {}
    display_values = {}

    for index, ref in enumerate(references):
        name = ref.group(1).strip()
        component = by_var.get(_normalize_name(name))
        answer = component.get("answer") if component else None
        extraction_status = (
            component.get("extraction_status", "unresolved") if component else "unresolved"
        )
        numeric_value = _signed_number(answer)
        used_as_zero = False

        if numeric_value is None and str(answer or "").strip().upper() in {"N/A", "NA", "NONE"}:
            if extraction_status == "verified_na":
                numeric_value = 0.0
                used_as_zero = True
            else:
                missing_components.append(name)
        elif numeric_value is None:
            missing_components.append(name)

        alias = f"component_{index}"
        if numeric_value is not None:
            symbols[alias] = numeric_value
            display_values[ref.group(0)] = "0" if used_as_zero else _format_signed(numeric_value)
        else:
            display_values[ref.group(0)] = "N/A (unresolved)"

        components.append({
            "variable": name,
            "answer": answer if answer is not None else "N/A",
            "numeric_value": numeric_value,
            "extraction_status": extraction_status,
            "used_as_zero": used_as_zero,
            "source_fields": list(component.get("source_fields") or []) if component else [],
            "source_page": component.get("page_number", -1) if component else -1,
            "source_heading": component.get("source_heading") if component else None,
            "source_link": component.get("source_link", "N/A") if component else "N/A",
        })

    alias_index = 0

    def replace_reference(match: re.Match) -> str:
        nonlocal alias_index
        alias = f"component_{alias_index}"
        alias_index += 1
        return alias

    safe_expression = _FORMULA_REF_RE.sub(replace_reference, formula)
    display_expression = _FORMULA_REF_RE.sub(
        lambda match: display_values.get(match.group(0), "N/A (unresolved)"),
        formula,
    )

    if missing_components:
        unique_missing = list(dict.fromkeys(missing_components))
        component_display = "; ".join(
            f"{part['variable']}={_format_signed(part['numeric_value'])}"
            if part["numeric_value"] is not None and not part["used_as_zero"]
            else (
                f"{part['variable']}=N/A (verified; used as 0)"
                if part["used_as_zero"]
                else f"{part['variable']}=N/A (unresolved)"
            )
            for part in components
        )
        return {
            "status": "incomplete",
            "formula": formula,
            "components": components,
            "missing_components": unique_missing,
            "expression": display_expression,
            "display": (
                f"Incomplete calculation — unresolved: {', '.join(unique_missing)}. "
                f"Components: {component_display}."
            ),
            "result": None,
            "message": "One or more required components are unresolved.",
        }

    try:
        tree = ast.parse(safe_expression, mode="eval")

        def evaluate(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return evaluate(node.body)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return float(node.value)
            if isinstance(node, ast.Name) and node.id in symbols:
                return symbols[node.id]
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = evaluate(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp):
                left, right = evaluate(node.left), evaluate(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
            raise ValueError(f"Unsupported formula element: {type(node).__name__}")

        result = evaluate(tree)
        if not math.isfinite(result):
            raise ValueError("Formula result is not finite.")
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return {
            "status": "error",
            "formula": formula,
            "components": components,
            "missing_components": [],
            "expression": display_expression,
            "display": f"Calculation error: {exc}",
            "result": None,
            "message": str(exc),
        }

    component_display = "; ".join(
        f"{part['variable']}={_format_signed(part['numeric_value'])}"
        if not part["used_as_zero"]
        else f"{part['variable']}=N/A (verified; used as 0)"
        for part in components
    )
    return {
        "status": "calculated",
        "formula": formula,
        "components": components,
        "missing_components": [],
        "expression": display_expression,
        "display": (
            f"Components: {component_display}. "
            f"Calculation: {display_expression} = {_format_signed(result)}"
        ),
        "result": result,
        "message": None,
    }


def _format_calculation_details(details: Any) -> str:
    if not isinstance(details, dict):
        return ""
    return str(details.get("display") or details.get("message") or "")


def _compute_income_statement_subtotals(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    excel_data: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    rows = sorted(
        (metric for metric in excel_data if metric.get("worksheet") == "Income_Statement"),
        key=lambda metric: _safe_int(metric.get("row_id"), 0),
    )
    if not rows:
        return

    for year, items in answers_by_year.items():
        by_var = {
            _normalize_name(item.get("variable")): item
            for item in items
            if item.get("worksheet") == "Income_Statement"
        }
        for metric in rows:
            if not _is_calculated_subtotal(metric):
                continue
            item = by_var.get(_normalize_name(metric.get("variable")))
            if item is None:
                continue

            formula = str(metric.get("formula") or item.get("formula") or "").strip()
            details = _evaluate_formula(formula, by_var)
            item["formula"] = formula
            item["calculation_details"] = details
            item["calculation_display"] = _format_calculation_details(details)
            item["source_fields"] = []
            item["source_heading"] = None
            item["source_text"] = None
            item["source_link"] = "N/A"
            item["page_number"] = -1
            item["rag_extracted"] = "No"
            item["retrieved_chunks"] = []

            if details["status"] == "calculated":
                item["answer"] = _format_signed(details["result"])
                item["confidence"] = 1.0
                item["extraction_status"] = "calculated"
                errors.append(
                    f"{metric.get('variable')} ({year}) calculated: {item['answer']}"
                )
            else:
                item["answer"] = "N/A"
                item["confidence"] = 0.0
                item["extraction_status"] = f"calculation_{details['status']}"
                errors.append(
                    f"{metric.get('variable')} ({year}) {details['status']}: "
                    f"{item['calculation_display']}"
                )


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
            _safe_int(p.get("page_number") if p.get("page_number") is not None else p.get("page"), 0),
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
        (metric for metric in excel_data if not _is_calculated_subtotal(metric)),
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
            str(metric.get("variable") or ""),
        ),
    )
    if not to_extract:
        _compute_income_statement_subtotals(answers_by_year, excel_data, errors)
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

    # Pass 2: deterministic recovery pass with wider recall for any metrics still N/A across all years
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
