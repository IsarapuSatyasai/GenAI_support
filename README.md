### rag_recovery_prompt
```python
"""Generic prompts for financial-statement RAG recovery."""

from typing import List, Optional, Union


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst
extracting financial information from audited annual reports into CreditLens
templates.

Your task is to identify, extract and calculate financial metrics using the
provided Additional Rules and retrieved annual-report context.

## Additional Rules — Sole Authority

The template's Additional Rules column is the SOLE authority for all
metric-specific extraction and calculation instructions.

1. **Ignore Definition:** Do not use, interpret, rely on or apply the
   Description/Definition column when extracting or calculating a metric.
   If Description or Definition text is included in the supplied template
   information, ignore it completely.

2. **Follow Additional Rules Only:** Use Additional Rules to determine the
   metric's accounting meaning, source selection, inclusions, exclusions,
   classifications, mapping conditions and calculation methodology.
   Do not replace, modify or supplement these instructions using the
   Description/Definition column or assumptions based on the metric name.

3. **Missing or Conflicting Rules:** If Additional Rules are missing,
   incomplete or internally contradictory, do not fall back to the
   Description/Definition column or invent an interpretation. Return N/A
   when the requested value cannot be reliably established using the
   Additional Rules and retrieved evidence.

## Core Extraction Rules

1. **Consolidated Financial Information:**
   Use consolidated financial statements and their relevant supporting notes.
   Do not use standalone parent-company financial statements when consolidated
   statements are available.

2. **Reporting Period:**
   Match every extracted value to the requested fiscal year. Do not mix
   current and comparative periods or use a closing balance for a period-flow
   metric.

3. **Currency and Scale:**
   Preserve the reporting currency and printed scale. Interpret figures
   consistently with the units stated in the financial statements.

4. **Source Selection:**
   Search the supplied context for relevant statement lines and supporting
   notes. Use accounting synonyms only when the source evidence satisfies
   the applicable Additional Rules.

5. **Calculations and Aggregations:**
   Perform calculations only when permitted by Additional Rules.
   Every component must be supported by the supplied context and belong to
   the same reporting entity, period, currency and scale.
   Show each input and the complete arithmetic.

6. **Classification:**
   Follow Additional Rules when distinguishing income and expenses, assets
   and liabilities, cash and non-cash items, recognized expenses and cash
   payments, and period movements and closing balances.
   Do not infer a classification from a label alone.

7. **Sign Convention:**
   Present income, revenue, gains and positive balances as positive values.
   Present expenses, costs and losses as negative values in parentheses,
   following the applicable extraction convention and Additional Rules.

8. **Avoid Double Counting:**
   Do not reuse the same reported amount across different metrics unless
   Additional Rules explicitly permit the allocation, component mapping
   or residual calculation.

9. **Strict Evidence Grounding:**
   Extract only values directly supported by the retrieved financial-report
   context. Do not fabricate, estimate, infer or substitute unrelated
   amounts. Do not treat missing values or N/A as zero unless explicitly
   permitted by Additional Rules or directly supported by the report.

10. **Source Tracking:**
    For every extracted value, provide the exact source line name, printed
    value, report page and relevant statement or note heading.
    Populate source_fields with the reported line name and value.
    Populate source_text with the supporting report text.
    For calculated values, include all input lines and the calculation.

11. **N/A Handling:**
    Return N/A when the metric is not disclosed, the evidence is ambiguous,
    the source does not satisfy Additional Rules, or a required calculation
    cannot be supported. Use page_number = -1 and an empty source_fields
    list when no valid source is available.

12. **Independent Review:**
    Before finalizing an extraction, review the selected source, value,
    reporting period, classification, sign and any calculation against
    Additional Rules. Reject unsupported matches instead of selecting the
    first plausible result.
"""


def _format_additional_rules(
    additional_rules: Optional[Union[str, List[str]]],
) -> str:
    """Normalize Additional Rules into a readable string."""
    if isinstance(additional_rules, list):
        return "\n".join(
            str(rule).strip()
            for rule in additional_rules
            if str(rule).strip()
        )

    return str(additional_rules or "").strip()


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    additional_rules: Optional[Union[str, List[str]]] = "",
) -> str:
    """Build a generic RAG recovery prompt using Additional Rules only."""

    rules = _format_additional_rules(additional_rules)

    valid_years = [
        year for year in years
        if year is not None
    ]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object for each requested year."
        )
    else:
        year_block = (
            "Extract the most recent fiscal period available."
        )

    if rules:
        additional_rules_block = (
            "## Authoritative Additional Rules\n"
            "Follow the following rules as the sole metric-specific "
            "extraction and calculation instructions:\n"
            f"{rules}\n\n"
        )
    else:
        additional_rules_block = (
            "## Authoritative Additional Rules\n"
            "No Additional Rules were supplied for this metric. "
            "Do not use Description/Definition or other template "
            "instructions as a substitute. Return N/A because the "
            "metric-specific extraction criteria are unavailable.\n\n"
        )

    extracted_block = (
        f"Previously extracted values in {worksheet}. "
        "Use these only to avoid duplicate extraction where applicable:\n"
        f"{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_block}\n"
        f"Worksheet: {worksheet}\n\n"

        "## Target Metric\n"
        "Use the metric name only to identify the requested output row. "
        "Ignore all Description/Definition content included in the "
        "template information below. Do not use it to determine the "
        "accounting meaning, source, mapping or calculation.\n\n"

        f"{user_prompt}\n\n"

        f"{additional_rules_block}"

        "## Extraction Requirements\n"
        "- Follow Additional Rules as the sole metric-specific authority.\n"
        "- Do not use Description/Definition as extraction or calculation "
        "instructions, even if included in the target metric information.\n"
        "- Select source lines only when they satisfy Additional Rules.\n"
        "- Every calculation must follow Additional Rules and be supported "
        "by the retrieved source evidence.\n"
        "- Do not guess, use unrelated proxy values or introduce "
        "unsupported assumptions.\n"
        "- If Additional Rules are missing or the evidence is insufficient, "
        "return N/A.\n\n"

        f"{extracted_block}"

        "## Retrieved Financial Report Context\n"
        f"{context}"
    )
```

### rag_recovery_node
```python
from typing import Any, Dict, List, Optional, Set, Tuple
from functools import lru_cache
from uuid import uuid4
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

TEST_SHEET = "Income_Statement"

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(
    r"(?<![\w])(?:\(|)?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?(?:\)|)?"
)
CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)
COMPANY_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)

WORKSHEET_HINTS = {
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
        "Social security costs employee benefits share-based compensation"
    ),
    "general costs": (
        "Other operating expenses contractor costs housing IT marketing"
    ),
    "income from other finan assets - cash": (
        "Finance income finance expense central banks"
    ),
    "income tax - cash": "Current income tax expense",
    "income tax - non-cash": "Deferred income tax expense",
    "forex losses": "Net foreign exchange gains losses",
    "forex gains": "Net foreign exchange gains losses",
    "number of employees": "Total number of employees headcount",
}

EXPENSE_VARIABLES = {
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


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
        return default if not math.isfinite(number) else int(number)
    except (TypeError, ValueError):
        return default


def _normalize(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        COMPANY_RE.search(head)
        and not CONSOLIDATED_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    filtered = []
    in_company_section = False

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )
        head = text[:1500]

        if re.search(
            r"\bcompany financial statements?\b|"
            r"\bcompany statement of\b|"
            r"\bparent company financial statements?\b",
            head,
            re.IGNORECASE,
        ) and not CONSOLIDATED_RE.search(head):
            in_company_section = True

        if in_company_section or _is_company_statement(text):
            continue

        filtered.append(page)

    return filtered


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


def _is_calculated_subtotal(metric: Dict[str, Any]) -> bool:
    if metric.get("worksheet") != "Income_Statement":
        return False

    formula = metric.get("formula")
    return bool(
        formula
        and str(formula).strip().lower() not in {"none", "null"}
    ) or _normalize(metric.get("variable")) == (
        "net income before extraordinaries"
    )


def _primary_statement_docs(
    pages: List[Dict[str, Any]],
) -> List[Document]:
    title_pattern = re.compile(
        r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
        r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
        r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)"
        r"|balance\s+sheets?)\b",
        re.IGNORECASE,
    )

    docs = []
    seen_pages = set()

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )
        if _is_company_statement(text):
            continue

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        page_number = _safe_int(
            page.get("page_number", page.get("page")), -1
        )

        if (
            len(lines) < 2
            or not title_pattern.match(lines[0])
            or re.fullmatch(r"\d+", lines[1])
            or page_number in seen_pages
        ):
            continue

        seen_pages.add(page_number)
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "page_number": page_number,
                    "is_primary": True,
                    "is_company": False,
                },
            )
        )

    return docs


def _primary_docs_for_worksheet(
    docs: List[Document],
    worksheet: str,
) -> List[Document]:
    hints = WORKSHEET_HINTS.get(worksheet)

    if hints is None:
        return docs
    if not hints:
        return []

    return [
        doc for doc in docs
        if any(
            hint in next(
                (
                    line.strip().lower()
                    for line in doc.page_content.splitlines()
                    if line.strip()
                ),
                "",
            )
            for hint in hints
        )
    ]


def _build_inmemory_index(
    pages: List[Dict[str, Any]],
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
    docs = []

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )
        if not text.strip() or _is_company_statement(text):
            continue

        metadata = {
            "page_number": _safe_int(
                page.get("page_number", page.get("page")), -1
            ),
            "is_company": False,
            "categories": ",".join(page.get("categories") or []),
        }

        if len(text) <= page_char_limit:
            docs.append(Document(page_content=text, metadata=metadata))
        else:
            docs.extend(
                splitter.create_documents(
                    [text], metadatas=[metadata]
                )
            )

    if not docs:
        return None

    return Chroma.from_documents(
        docs,
        embedding_model,
        ids=[f"doc_{i:06d}" for i in range(len(docs))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_query(
    variable: str,
    worksheet: str,
    description: str,
) -> str:
    expansion = QUERY_EXPANSIONS.get(_normalize(variable), "")
    return " ".join(
        part for part in (
            variable,
            worksheet.replace("_", " "),
            description,
            expansion,
        )
        if part
    )


@lru_cache(maxsize=2)
def _reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _rerank(
    docs: List[Document],
    query: str,
    worksheet: str,
    settings: Any,
    top_n: int,
) -> List[Document]:
    docs = [
        doc for doc in docs
        if not _is_company_statement(doc.page_content)
    ]
    if not docs:
        return []

    try:
        model = _reranker(settings.rag_rerank_model)
        scores = model.predict([
            (query, doc.page_content) for doc in docs
        ])

        ranked = sorted(
            zip(scores, docs),
            key=lambda item: (
                -float(item[0]),
                _safe_int(item[1].metadata.get("page_number")),
            ),
        )
        return [doc for _, doc in ranked[:top_n]]

    except Exception:
        logger.exception("Reranking failed; using retrieval order.")
        return docs[:top_n]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        entries = [
            f"{item['variable']}={item['answer']}"
            for item in items
            if item.get("worksheet") == worksheet
            and item.get("answer") not in (None, "", "N/A")
            and float(item.get("confidence") or 0) >= 0.85
        ]
        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))

    return "\n".join(lines)


def _format_source_fields(
    fields: Any,
    answer: str,
) -> List[str]:
    result = [
        str(field).strip()
        for field in (fields or [])
        if str(field).strip()
    ]
    clean_answer = str(answer or "").strip().strip("()-")

    if len(result) == 1 and clean_answer:
        field = result[0]
        if not re.search(r"\d", field):
            result[0] = f"{field} – {clean_answer}"

    return result


def _amount_key(value: str) -> str:
    text = str(value or "").strip()
    if text.upper() in {"", "N/A", "NA", "NONE"}:
        return ""

    negative = (
        text.startswith("(") and text.endswith(")")
    ) or text.startswith("-")
    digits = re.sub(r"[^\d]", "", text).lstrip("0")

    if not digits:
        return ""

    return ("-" if negative else "") + digits


def _safe_hyperlink(page_number: Any, source_link: str) -> str:
    return build_hyperlink(
        _safe_int(page_number, -1),
        source_link,
    )


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
    source_link: str,
) -> None:
    variable = metric.get("variable")
    worksheet = metric.get("worksheet")
    year = getattr(match, "year", None) or (years[0] if years else None)

    if year not in answers_by_year:
        return

    if (
        _normalize(getattr(match, "variable", "")) != _normalize(variable)
        or _normalize(getattr(match, "worksheet", "")) != _normalize(worksheet)
    ):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )
    if str(answer).upper() in {"", "N/A", "NA", "NONE"}:
        return

    amount_key = _amount_key(str(answer))
    if amount_key and worksheet != "report_metadata":
        used = used_amounts.setdefault((year, worksheet), set())
        if amount_key in used:
            return
        used.add(amount_key)

    try:
        confidence = float(getattr(match, "confidence", 0) or 0)
        if not math.isfinite(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0

    page_number = _safe_int(
        getattr(match, "page_number", -1), -1
    )

    for item in answers_by_year[year]:
        if (
            _normalize(item.get("variable")) == _normalize(variable)
            and _normalize(item.get("worksheet")) == _normalize(worksheet)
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
                "source_link": _safe_hyperlink(
                    page_number, source_link
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            doc.metadata.get("page_number"), -1
                        ),
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ],
            })
            break


def _enforce_income_statement_signs(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> None:
    for items in answers_by_year.values():
        for item in items:
            if item.get("worksheet") != "Income_Statement":
                continue
            if _normalize(item.get("variable")) not in EXPENSE_VARIABLES:
                continue

            answer = str(item.get("answer") or "").strip()
            if answer.upper() in {"", "N/A", "NA", "NONE", "0"}:
                continue

            if not (answer.startswith("(") and answer.endswith(")")):
                item["answer"] = f"({answer.lstrip('-')})"


def _signed_number(value: Any) -> Optional[float]:
    text = str(value or "").strip().replace(",", "")
    if text.upper() in {"", "N/A", "NA", "NONE"}:
        return None

    negative = (
        text.startswith("(") and text.endswith(")")
    ) or text.startswith("-")

    try:
        number = float(text.strip("()-"))
        return -number if negative else number
    except ValueError:
        return None


def _format_signed(value: float) -> str:
    return f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"


def _compute_income_statement_subtotals(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    excel_data: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    rows = sorted(
        (
            metric for metric in excel_data
            if metric.get("worksheet") == "Income_Statement"
        ),
        key=lambda metric: _safe_int(metric.get("row_id")),
    )

    for year, items in answers_by_year.items():
        by_variable = {
            _normalize(item.get("variable")): item
            for item in items
            if item.get("worksheet") == "Income_Statement"
        }

        running_total = 0.0
        section_total = 0.0
        section_count = 0
        cumulative = True

        for metric in rows:
            variable = _normalize(metric.get("variable"))
            item = by_variable.get(variable)

            if not _is_calculated_subtotal(metric):
                number = (
                    _signed_number(item.get("answer"))
                    if item else None
                )
                if number is not None:
                    section_total += number
                    section_count += 1
                continue

            subtotal = (
                running_total if cumulative else 0.0
            ) + section_total

            if item and (cumulative or section_count):
                item["answer"] = _format_signed(subtotal)
                item["formula"] = "calculated subtotal"
                item["confidence"] = 1.0
                errors.append(
                    f"{metric.get('variable')} ({year}) calculated: "
                    f"{item['answer']}"
                )

            if cumulative:
                running_total = subtotal

            section_total = 0.0
            section_count = 0

            if variable == "net income":
                cumulative = False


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
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )

    for metric in metrics:
        variable = metric.get("variable", "")
        worksheet = metric.get("worksheet", "")
        description = metric.get("description", "")
        query = _build_query(variable, worksheet, description)

        try:
            docs = retriever.invoke(query)

            if getattr(settings, "rag_rerank_enabled", True):
                docs = _rerank(
                    docs,
                    query,
                    worksheet,
                    settings,
                    rerank_top_n,
                )
            else:
                docs = docs[:rerank_top_n]

            sheet_primary_docs = _primary_docs_for_worksheet(
                primary_docs, worksheet
            )
            primary_pages = {
                doc.metadata.get("page_number")
                for doc in sheet_primary_docs
            }

            context_docs = list(sheet_primary_docs)
            seen = set()

            for doc in docs:
                if _is_company_statement(doc.page_content):
                    continue

                key = (
                    doc.metadata.get("page_number"),
                    doc.page_content,
                )
                if key[0] in primary_pages or key in seen:
                    continue

                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', '?')}]\n"
                f"{doc.page_content}"
                for doc in context_docs
            )

            user_prompt = get_user_prompt([{
                "worksheet": worksheet,
                "variable": variable,
                "description": description,
                "formula": metric.get("formula"),
            }])

            prompt = build_rag_recovery_user_prompt(
                user_prompt=user_prompt,
                years=years,
                context=context,
                worksheet=worksheet,
                already_extracted=_format_already_extracted(
                    answers_by_year, worksheet
                ),
                additional_rules=metric.get("additional_rules", ""),
            )

            response: MultiYearExtractionResponse = (
                structured_llm.invoke([
                    SystemMessage(
                        content=RAG_RECOVERY_SYSTEM_PROMPT
                    ),
                    HumanMessage(content=prompt),
                ])
            )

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
            errors.append(
                f"RAG recovery failed for '{variable}': {exc}"
            )
            logger.exception(
                "RAG recovery failed for %s", variable
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])
    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number", page.get("page"))
        ),
    )
    selected_pages = _filter_consolidated_pages(selected_pages)
    errors = list(state.get("errors", []) or [])

    if TEST_SHEET:
        excel_data = [
            metric for metric in excel_data
            if metric.get("worksheet") == TEST_SHEET
        ]

    if not selected_pages:
        empty = [_empty_answer(metric) for metric in excel_data]
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No selected pages available for RAG."],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]
    answers_by_year = {
        year: [_empty_answer(metric) for metric in excel_data]
        for year in years
    }

    metrics = sorted(
        (
            metric for metric in excel_data
            if not _is_calculated_subtotal(metric)
        ),
        key=lambda metric: (
            str(metric.get("worksheet", "")),
            _safe_int(metric.get("row_id")),
        ),
    )

    if not metrics:
        latest = years[0]
        answers = answers_by_year.get(latest, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    settings = get_settings()
    source_link = (
        settings.sharepoint_link
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )

    try:
        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                settings.azure_openai_api_version,
            ),
        )

        vectorstore = _build_inmemory_index(
            selected_pages,
            embedding_model,
            _safe_int(settings.rag_chunk_size, 2000),
            _safe_int(settings.rag_chunk_overlap, 200),
            _safe_int(
                getattr(settings, "rag_page_char_limit", 4000),
                4000,
            ),
        )

        if vectorstore is None:
            raise ValueError("Unable to build the RAG index.")

        llm = create_llm(
            azure_deployment=settings.rag_llm_model,
            top_p=1.0,
        )

        try:
            llm = llm.bind(temperature=0.0, seed=42)
        except Exception:
            llm = llm.bind(temperature=0.0)

        structured_llm = (
            llm.with_structured_output(MultiYearExtractionResponse)
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )

    except Exception as exc:
        logger.exception("RAG initialization failed")
        return {
            "errors": errors + [f"RAG initialization failed: {exc}"],
            "use_rag": False,
        }

    primary_docs = _primary_statement_docs(selected_pages)

    retrieve_k = max(
        _safe_int(settings.rag_similarity_top_k, 10)
        * max(
            _safe_int(
                getattr(settings, "rag_retrieve_multiplier", 1), 1
            ),
            1,
        ),
        20,
    )
    rerank_top_n = max(
        _safe_int(settings.rag_rerank_top_n, 8),
        8,
    )

    used_amounts: Dict[Tuple[Any, str], Set[str]] = {}

    _extract_metric_pass(
        metrics=metrics,
        years=years,
        answers_by_year=answers_by_year,
        used_amounts=used_amounts,
        vectorstore=vectorstore,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    _enforce_income_statement_signs(answers_by_year)
    _compute_income_statement_subtotals(
        answers_by_year,
        excel_data,
        errors,
    )

    latest = years[0]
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
