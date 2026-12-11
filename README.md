### rag_recovery_prompt
```python
"""Prompt construction for financial statement RAG recovery."""

from typing import Any, Iterable


RAG_RECOVERY_SYSTEM_PROMPT = """
You are a financial analyst specializing in financial statement extraction,
accounting classification and financial spreading.

Recover the requested metric from the supplied annual-report context.
Follow the metric definition in the template and support every value with
evidence from the retrieved report.

## 1. Template interpretation

Use the requested worksheet, variable name, Description, Formula,
Additional Rules and Remarks together.

Apply these principles:

- The Variable and Description identify the financial concept.
- Formula defines the template's calculation relationship when one is
  provided. For subtotal metrics, follow that template calculation rather
  than substituting a company-specific subtotal with a different definition.
- Additional Rules provide supplementary terminology, classification,
  inclusion and exclusion context. They are not a mandatory gate and their
  absence does not prevent extraction.
- A blank Formula field, or a placeholder such as "-" or "N/A", means that
  no explicit formula has been supplied. Do not interpret a placeholder as
  an arithmetic operator or as a reason to reject the metric.
- Do not invent missing calculation dependencies or silently change the
  template definition.

The template's meaning takes precedence over superficial similarity between
a report caption and the requested variable.

## 2. Identify the right financial concept

Match the actual meaning of the requested metric, not merely a similar
word or nearby amount.

Pay particular attention to these distinctions:

- Revenue streams versus geographic, customer, merchant or channel
  breakdowns of an already reported revenue total.
- Cost of goods sold versus costs incurred from financial institutions,
  contractor/subcontractor costs and general operating expenses.
- Contractor costs versus inventory costs and employee costs.
- Current-period pension expense versus expected future pension
  contributions, cash contributions paid or closing pension liabilities.
- Workforce employee costs versus management-board remuneration.
- Equity-settled versus cash-settled share-based compensation.
- Lease expense recognised in the period versus lease cash payments,
  lease-liability repayments, lease interest and right-of-use depreciation.
- Other operating expenses versus the residual general-cost amount after
  removing costs separately assigned to dedicated template rows.
- Depreciation of tangible and right-of-use assets versus amortisation of
  intangible assets and impairment charges.
- Current income-tax expense versus cash taxes paid; deferred tax expense
  versus current tax expense.
- Total employee headcount versus average headcount and full-time
  equivalents (FTE).
- Finance income, interest income, finance expense, fair-value movements,
  foreign-exchange results and derivative movements.

Treat labels such as "cash" and "non-cash" according to the template
Description and accounting classification. They do not automatically mean
that the amount must be taken from the cash-flow statement.

Do not use a management-board-only disclosure as a proxy for consolidated
workforce expenses when consolidated employee-benefit totals are available.

## 3. Source selection and reporting scope

Use only the supplied Retrieved Financial Report Context and any
Previously Extracted Values supplied in the user prompt.

Prefer evidence in this order:

1. Consolidated primary financial statements.
2. Relevant notes to the consolidated financial statements.
3. Other supporting consolidated disclosures.

A supporting note may be the best source for a component that is aggregated
on the face of the primary statement. Use notes to disaggregate combined
captions when the note supports the requested classification.

Do not use standalone parent-company figures when consolidated values are
requested and consolidated information is available.

Do not combine information for different entities, reporting scopes,
currencies, units or financial periods.

## 4. Directly reported metrics

For an atomic metric that is directly reported:
```

### rag_recovery_node
```python

import logging
import math
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import build_hyperlink, detect_years
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)
from prompts.user_prompt import get_user_prompt

TEST_WORKSHEET = "Income_Statement"

logger = logging.getLogger(__name__)

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)

CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)

WORKSHEET_HINTS = {
    "income_statement": ("income", "profit", "comprehensive income"),
    "fixed_and_noncurrent_assets": ("financial position", "balance sheet"),
    "current_assets": ("financial position", "balance sheet"),
    "net_worth": ("financial position", "balance sheet", "equity"),
    "other_risk_bearing_capital": ("financial position", "balance sheet"),
    "provisions": ("financial position", "balance sheet"),
    "long_term_liabilities": ("financial position", "balance sheet"),
    "current_liabilities": ("financial position", "balance sheet"),
}

QUERY_EXPANSIONS = {
    "3rd party svc's (sub-contr work)": (
        "contractor costs subcontracted third-party operating expenses"
    ),
    "pension costs & empl benefit - cash": (
        "pension costs employee benefits defined contribution"
    ),
    "other labour costs": (
        "social security costs employee compensation"
    ),
    "general costs": "other operating expenses operating costs",
    "income tax - cash": "income tax paid cash taxes",
    "income tax - non-cash": "deferred income tax expense",
    "forex losses": "foreign exchange losses currency translation",
    "forex gains": "foreign exchange gains currency translation",
    "number of employees": "employee headcount average employees workforce",
}


def _normalize(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _page_number(page: Dict[str, Any]) -> int:
    value = page.get("page_number")
    if value is None:
        value = page.get("page")
    return _safe_int(value, -1)


def _page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _metric_key(metric: Dict[str, Any]) -> Tuple[str, str]:
    return (
        _normalize(metric.get("worksheet")),
        _normalize(metric.get("variable")),
    )


def _metric_additional_rules(metric: Dict[str, Any]) -> str:
    """Read optional supplementary metric context from the template."""

    aliases = {
        "additional rules",
        "additional rule",
        "additional_rules",
        "additionalrules",
    }

    for key, value in metric.items():
        if _normalize(key).replace("_", " ") not in aliases:
            continue

        if value is None:
            return ""

        if isinstance(value, list):
            return "\n".join(
                str(rule).strip()
                for rule in value
                if str(rule).strip()
            )

        return str(value).strip()

    return ""


def _resolve_year(value: Any, years: List[Any]) -> Any:
    """Resolve a returned year without accepting explicit mismatches."""

    if value is None or str(value).strip() == "":
        return years[0] if len(years) == 1 else None

    for year in years:
        if str(year).strip() == str(value).strip():
            return year

    match = YEAR_RE.search(str(value))

    if match:
        candidate = int(match.group())

        for year in years:
            if _safe_int(year) == candidate:
                return year

    return None


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]

    if not COMPANY_STATEMENT_RE.search(head):
        return False

    return not bool(CONSOLIDATED_RE.search(head))


def _filter_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Remove standalone parent-company statement pages."""

    return [
        page for page in pages
        if not _is_company_statement(_page_text(page))
    ]


def _build_index(
    pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
) -> Optional[Chroma]:
    """Build one reusable in-memory vector index."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []

    for page in pages:
        text = _page_text(page).strip()

        if not text or _is_company_statement(text):
            continue

        metadata = {
            "page_number": _page_number(page),
            "categories": str(page.get("categories") or ""),
        }

        page_docs = splitter.create_documents(
            [text],
            metadatas=[metadata],
        )
        documents.extend(page_docs)

    if not documents:
        return None

    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        ids=[f"rag_{uuid4().hex}_{i}" for i in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _primary_statement_docs(
    pages: List[Dict[str, Any]],
) -> List[Document]:
    """Identify consolidated primary statement pages."""

    title_re = re.compile(
        r"^consolidated\s+.*(?:income|profit|financial position|"
        r"balance sheet|cash flow|equity)",
        re.IGNORECASE,
    )

    documents = []

    for page in pages:
        text = _page_text(page)

        if _is_company_statement(text):
            continue

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        if not lines or not title_re.search(lines[0]):
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "page_number": _page_number(page),
                    "is_primary": True,
                },
            )
        )

    return documents


def _primary_docs_for_worksheet(
    documents: List[Document],
    worksheet: str,
) -> List[Document]:
    hints = WORKSHEET_HINTS.get(_normalize(worksheet))

    if not hints:
        return []

    return [
        doc for doc in documents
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


def _build_query(metric: Dict[str, Any]) -> str:
    """Build a retrieval query using metric information and context."""

    variable = str(metric.get("variable") or "")
    worksheet = str(metric.get("worksheet") or "")
    description = str(metric.get("description") or "")
    formula = str(metric.get("formula") or "")
    additional_rules = _metric_additional_rules(metric)

    expansion = QUERY_EXPANSIONS.get(
        _normalize(variable),
        "",
    )

    parts = [
        variable,
        description,
        formula,
        expansion,
        additional_rules,
        worksheet.replace("_", " "),
    ]

    return " ".join(
        part.strip()
        for part in parts
        if part and part.strip()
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


def _missing_years(
    metric: Dict[str, Any],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> List[Any]:
    """Identify years for which a metric has no extracted answer."""

    missing = []

    for year in years:
        matches = [
            answer
            for answer in answers_by_year.get(year, [])
            if _metric_key(answer) == _metric_key(metric)
        ]

        if not matches or all(
            str(item.get("answer") or "").strip().upper()
            in {"", "N/A", "NA", "NONE"}
            for item in matches
        ):
            missing.append(year)

    return missing


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    year: Any,
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    """Validate and apply a structured extraction result."""

    if year not in answers_by_year:
        return

    if (
        _normalize(getattr(match, "variable", None))
        != _normalize(metric.get("variable"))
    ):
        return

    if (
        _normalize(getattr(match, "worksheet", None))
        != _normalize(metric.get("worksheet"))
    ):
        return

    answer = str(getattr(match, "answer", "") or "").strip()

    if answer.upper() in {"", "N/A", "NA", "NONE"}:
        return

    try:
        confidence = float(getattr(match, "confidence", 0.0))
    except (TypeError, ValueError):
        return

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return

    page = _safe_int(getattr(match, "page_number", -1))

    valid_pages = {
        _safe_int(doc.metadata.get("page_number"))
        for doc in retrieved_docs
    }

    if page < 0 or page not in valid_pages:
        logger.warning(
            "Skipping answer for %s: page %s is not in retrieved context.",
            metric.get("variable"),
            page,
        )
        return

    source_fields = [
        str(field).strip()
        for field in (getattr(match, "source_fields", None) or [])
        if str(field).strip()
    ]

    for item in answers_by_year[year]:
        if (
            _metric_key(item) == _metric_key(metric)
            and str(item.get("answer") or "").upper() == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": confidence,
                "page_number": page,
                "source_fields": source_fields,
                "formula": metric.get("formula"),
                "source_heading": getattr(
                    match, "source_heading", None
                ),
                "source_text": getattr(
                    match, "source_text", None
                ) or "",
                "source_link": build_hyperlink(page, source_link),
                "rag_extracted": "Yes",
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            doc.metadata.get("page_number")
                        ),
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ],
            })
            break


def _extract_metric_pass(
    *,
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    vectorstore: Chroma,
    primary_docs: List[Document],
    structured_llm: Any,
    source_link: str,
    retrieve_k: int,
    errors: List[str],
) -> None:
    """Retrieve context and extract values for missing metrics."""

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )

    for metric in metrics:
        worksheet = metric.get("worksheet") or ""
        variable = metric.get("variable") or ""
        additional_rules = _metric_additional_rules(metric)

        target_years = _missing_years(
            metric,
            years,
            answers_by_year,
        )

        if not target_years:
            continue

        try:
            query = _build_query(metric)

            retrieved_docs = retriever.invoke(query)

            retrieved_docs = [
                doc for doc in retrieved_docs
                if not _is_company_statement(doc.page_content)
            ]

            sheet_primary_docs = _primary_docs_for_worksheet(
                primary_docs,
                worksheet,
            )

            context_docs = []
            seen = set()

            for doc in sheet_primary_docs + retrieved_docs:
                key = (
                    _safe_int(doc.metadata.get("page_number")),
                    doc.page_content,
                )

                if key not in seen:
                    context_docs.append(doc)
                    seen.add(key)

            if not context_docs:
                errors.append(
                    f"{variable} ({worksheet}): no context retrieved."
                )
                continue

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', '?')}]"
                f"\n{doc.page_content}"
                for doc in context_docs
            )

            user_metrics = [{
                "worksheet": worksheet,
                "variable": variable,
                "description": metric.get("description"),
                "formula": metric.get("formula"),
            }]

            user_prompt = get_user_prompt(user_metrics)

            recovery_prompt = build_rag_recovery_user_prompt(
                user_prompt=user_prompt,
                years=target_years,
                context=context,
                worksheet=worksheet,
                additional_rules=additional_rules,
                already_extracted="",
            )

            response = structured_llm.invoke([
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(content=recovery_prompt),
            ])

            errors.extend(response.errors or [])

            for match in response.answers or []:
                year = _resolve_year(
                    getattr(match, "year", None),
                    target_years,
                )

                if year is None:
                    continue

                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    year=year,
                    retrieved_docs=context_docs,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(
                f"RAG recovery error for {variable} "
                f"on {worksheet}: {exc}"
            )
            logger.exception(
                "RAG recovery failed for %s on %s",
                variable,
                worksheet,
            )


def _build_llm(settings: Any):
    """Initialize a deterministic structured extraction LLM."""

    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )

    try:
        llm = llm.bind(
            temperature=0.0,
            seed=42,
        )
    except Exception:
        llm = llm.bind(temperature=0.0)

    return (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )
    )


def rag_recovery(state: FinancialGraphState) -> dict:
    """Run financial RAG extraction and retry missing metrics."""

    metrics = [
        metric.copy()
        for metric in (state.get("excel_data", []) or [])
        if not TEST_WORKSHEET
        or metric.get("worksheet") == TEST_WORKSHEET
    ]
    errors = list(state.get("errors", []) or [])

    if not metrics:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                f"No template metrics supplied for worksheet: "
                f"{TEST_WORKSHEET}."
            ],
            "use_rag": False,
        }

    for metric in metrics:
        metric["additional_rules"] = _metric_additional_rules(metric)

    pages = sorted(
        state.get("selected_pages", []) or [],
        key=_page_number,
    )
    pages = _filter_pages(pages)

    if not pages:
        empty = [_empty_answer(metric) for metric in metrics]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No selected financial-report pages."],
            "use_rag": False,
        }

    years = detect_years(pages) or [None]

    answers_by_year = {
        year: [_empty_answer(metric) for metric in metrics]
        for year in years
    }

    settings = get_settings()

    source_link = (
        getattr(settings, "sharepoint_link", "")
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )

    chunk_size = max(
        _safe_int(getattr(settings, "rag_chunk_size", 2000), 2000),
        500,
    )
    chunk_overlap = max(
        _safe_int(getattr(settings, "rag_chunk_overlap", 200), 200),
        0,
    )
    retrieve_k = max(
        _safe_int(
            getattr(settings, "rag_similarity_top_k", 12),
            12,
        ),
        1,
    )
    retrieve_multiplier = max(
        _safe_int(
            getattr(settings, "rag_retrieve_multiplier", 1),
            1,
        ),
        1,
    )
    retrieve_k *= retrieve_multiplier

    try:
        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                settings.azure_openai_api_version,
            ),
        )

        vectorstore = _build_index(
            pages=pages,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if vectorstore is None:
            raise ValueError(
                "No valid documents available for indexing."
            )

        structured_llm = _build_llm(settings)

    except Exception as exc:
        logger.exception("RAG initialization failed.")

        empty = [_empty_answer(metric) for metric in metrics]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors + [f"RAG initialization failed: {exc}"],
            "use_rag": False,
        }

    primary_docs = _primary_statement_docs(pages)

    _extract_metric_pass(
        metrics=metrics,
        years=years,
        answers_by_year=answers_by_year,
        vectorstore=vectorstore,
        primary_docs=primary_docs,
        structured_llm=structured_llm,
        source_link=source_link,
        retrieve_k=retrieve_k,
        errors=errors,
    )

    retry_metrics = [
        metric
        for metric in metrics
        if _missing_years(metric, years, answers_by_year)
    ]

    if retry_metrics:
        _extract_metric_pass(
            metrics=retry_metrics,
            years=years,
            answers_by_year=answers_by_year,
            vectorstore=vectorstore,
            primary_docs=primary_docs,
            structured_llm=structured_llm,
            source_link=source_link,
            retrieve_k=retrieve_k * 2,
            errors=errors,
        )

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])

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
