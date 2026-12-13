### PROMPT
```python
import re
import unicodedata
from typing import Any, Dict, List, Optional


INCOME_STATEMENT_ADDITIONAL_RULES = {
    "Net Sales 1": """
Extract revenue from the sale of goods or services to customers.
Use reported net revenue or net sales. Exclude VAT and other
sales taxes collected on behalf of authorities. Do not use
gross billings, payment volume, transaction volume, or funds
processed as revenue unless the report explicitly identifies
the amount as recognized revenue.
""",
    "Cost of Goods Sold 1": """
Extract costs directly attributable to delivering the company's
products or services. Do not use total operating expenses or
general administrative expenses. Do not include an amount
already separately classified as third-party services.
""",
    "Cost of Goods Sold 2": """
Extract a separately disclosed cost-of-sales component only
when it is explicitly identifiable in the report. Do not reuse
the same amount extracted for Cost of Goods Sold 1. Do not
allocate an undisclosed residual.
""",
    "Cost of Goods Sold 3": """
Extract a separately disclosed cost-of-sales component only
when it is explicitly identifiable in the report. Do not reuse
amounts assigned to Cost of Goods Sold 1 or Cost of Goods Sold 2.
Do not infer a residual.
""",
    "3rd Party Svc's (Sub-Contr Work)": """
Extract costs paid to external service providers, subcontractors,
or third parties for work performed on behalf of the company.
Do not include employee salaries, internal personnel costs,
or general operating expenses. Do not use total cost of sales
unless the third-party component is separately identifiable.
""",
    "GROSS INCOME": """
Use reported gross profit or gross income when it represents
revenue less the relevant cost of sales. Do not substitute
revenue, EBITDA, or operating income. Do not calculate a
subtotal when the metric is marked PROCESSING: SUBTOTAL.
""",
    "Other Income": """
Extract operating or non-operating income not already included
in reported revenue, using the template's intended classification.
Exclude gains or income separately mapped to financial income,
foreign exchange, or extraordinary items. Do not double-count
income already included in net sales.
""",
    "Salaries": """
Extract employee salary and wage expenses. Include fixed and
variable employee remuneration where reported. Exclude
pension costs, share-based payment expenses, contractor fees,
and other employee benefits when separately disclosed.
""",
    "Pension Costs & Empl Benefit - cash": """
Extract cash-based pension contributions and employee benefit
expenses. Exclude non-cash pension movements, share-based
payment expenses, and amounts already classified as salaries.
Use the reported expense or contribution amount that matches
the reporting period.
""",
    "Pension Costs & Empl Benefit - non-cash": """
Extract non-cash pension and employee benefit expenses or
movements. Exclude cash contributions and ordinary salary
expenses. Do not classify a cash contribution as non-cash.
""",
    "Share Options & Assoc Costs - non-cash": """
Extract share-based payment expenses and associated non-cash
employee compensation costs. Use the income-statement expense
for the reporting year, not the fair value of outstanding options
or the number of options granted. Exclude cash-settled
compensation if separately identifiable.
""",
    "Other Labour Costs": """
Extract employee-related expenses not classified as salaries,
pension costs, employee benefits, or share-based payments.
Use separately disclosed staff-related costs only. Exclude
contractor and subcontractor costs unless the template
specifically includes them.
""",
    "Operating Lease payments": """
Extract operating lease expense or payments in accordance
with the template's cash operating lease definition. Do not
substitute total lease liabilities, right-of-use asset depreciation,
or financing lease interest. Avoid double-counting lease costs
included in another expense category.
""",
    "General Costs": """
Extract general and administrative operating expenses that
are not separately classified elsewhere in the template.
Exclude salaries, pension and employee benefits, share-based
payments, contractor costs, depreciation, amortisation,
impairments, and finance costs when separately disclosed.
Do not use total operating expenses if it includes categories
already extracted separately.
""",
    "Sustainable EBITDA": """
Use a specifically reported sustainable or normalized EBITDA
figure only when the report identifies it as such. Do not
substitute reported EBITDA or calculate an adjusted figure
from management commentary unless the report provides the
relevant reconciliation and the template permits it.
""",
    "EBITDA": """
Use reported EBITDA when explicitly disclosed. Do not
substitute EBIT, operating profit, or adjusted EBITDA for
reported EBITDA. If EBITDA is not reported, return N/A
unless the template explicitly permits a supported calculation.
""",
    "Depreciation": """
Extract depreciation expense for tangible assets and
right-of-use assets where included in the reported expense.
Exclude amortisation of intangible assets and impairment
charges when separately disclosed. Do not use accumulated
depreciation from the balance sheet.
""",
    "Amortisation": """
Extract amortisation expense for intangible assets. Exclude
depreciation of tangible assets and impairment charges when
separately disclosed. Do not use accumulated amortisation
from the balance sheet.
""",
    "EBIT": """
Use reported EBIT or operating profit when the report's
definition is consistent with earnings before interest and tax.
Do not substitute EBITDA, profit before tax, or net income.
Do not calculate EBIT unless the template explicitly permits it.
""",
    "Interest Received - cash": """
Extract interest income received or recognized as cash-based
interest income, according to the template definition.
Exclude interest receivable balances, non-cash fair-value
movements, dividend income, and other financial income
unless explicitly included in the reported interest amount.
""",
    "Interest Paid - cash": """
Extract cash-based interest expense or interest paid.
Exclude principal repayments, lease liabilities, and non-cash
finance movements unless the report explicitly includes them
in the relevant interest expense figure.
""",
    "Income from Other Finan Assets - cash": """
Extract cash income from other financial assets, such as
interest or distributions, when separately disclosed and
consistent with the template definition. Exclude fair-value
gains and other non-cash movements.
""",
    "Income from Other Finan Assets- non-cash": """
Extract non-cash income or gains from other financial assets,
including reported fair-value movements where applicable.
Exclude cash interest received and cash distributions.
Do not use the carrying value of financial assets.
""",
    "EBT": """
Use reported earnings or profit before tax. Exclude income tax
expense. Do not substitute EBIT, EBITDA, or net income.
""",
    "Income Tax - cash": """
Extract cash income tax paid or the cash-based tax expense
specified by the template. Do not use the total tax expense
when it includes deferred tax. Exclude tax payable balances
unless the template explicitly requests them.
""",
    "Income Tax - non-cash": """
Extract deferred or other non-cash income tax expense or
benefit. Exclude cash tax paid. Use the income-statement
amount for the reporting period, not the closing deferred
tax asset or liability balance.
""",
    "NET INCOME BEFORE EXTRAORDINARIES": """
Use reported profit after tax before extraordinary items
when separately disclosed. Do not substitute net income
after extraordinary items or profit before tax. Do not
calculate a residual unless the template explicitly permits it.
""",
    "Extraordinary Losses - cash": """
Extract separately disclosed extraordinary losses that are
cash-based and attributable to the reporting period.
Exclude ordinary operating expenses, non-cash impairments,
and foreign exchange losses unless the report classifies
them as extraordinary and the template permits inclusion.
""",
    "Extraordinary Losses - non-cash": """
Extract separately disclosed non-cash extraordinary losses.
Exclude cash-based extraordinary losses, ordinary operating
expenses, and amounts already classified as impairments
unless the template definition explicitly includes them.
""",
    "Extraordinary Gains - cash": """
Extract separately disclosed cash-based extraordinary gains.
Exclude ordinary revenue, operating income, and non-cash
fair-value gains unless the report explicitly classifies them
as extraordinary.
""",
    "Extraordinary Gains - non-cash": """
Extract separately disclosed non-cash extraordinary gains.
Exclude ordinary revenue, cash-based gains, and amounts
already classified as financial income unless the template
definition explicitly includes them.
""",
    "Forex Gains": """
Extract foreign exchange gains recognized in the income
statement for the reporting period. Exclude unrealized
balance-sheet translation movements unless recognized in
the income statement and consistent with the template.
""",
    "Forex Losses": """
Extract foreign exchange losses recognized in the income
statement for the reporting period. Exclude unrealized
balance-sheet translation movements unless recognized in
the income statement and consistent with the template.
""",
    "NET INCOME": """
Use reported net profit or loss after tax for the reporting
period. Do not substitute profit before tax, operating profit,
or earnings before extraordinary items. Preserve the
reported sign.
""",
    "Number of Employees": """
Extract the reported employee headcount for the relevant
reporting date or year. Prefer the explicitly reported
consolidated employee number. Do not use full-time
equivalents, average headcount, or contractor numbers
unless the template description specifically requests them.
""",
}


METRIC_ALIASES = {
    "costofgoodssold1": "Cost of Goods Sold 1",
    "costofgoodssold2": "Cost of Goods Sold 2",
    "costofgoodssold3": "Cost of Goods Sold 3",
    "3rdpartyservices": "3rd Party Svc's (Sub-Contr Work)",
    "3rdpartyservicessubcontractwork": "3rd Party Svc's (Sub-Contr Work)",
    "pensioncostsemplbenefitcash": "Pension Costs & Empl Benefit - cash",
    "pensioncostsemployeebenefitcash": "Pension Costs & Empl Benefit - cash",
    "pensioncostsemplbenefitnoncash": "Pension Costs & Empl Benefit - non-cash",
    "shareoptionsassoccostsnoncash": "Share Options & Assoc Costs - non-cash",
    "operatingleasepayments": "Operating Lease payments",
    "incomefromotherfinancialassetscash": "Income from Other Finan Assets - cash",
    "incomefromotherfinancialassetsnoncash": "Income from Other Finan Assets- non-cash",
    "netincomebeforeextraordinaries": "NET INCOME BEFORE EXTRAORDINARIES",
    "netincome": "NET INCOME",
    "numberofemployees": "Number of Employees",
}


def normalize_metric_name(value: Any) -> str:
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = value.casefold()
    return re.sub(r"[^a-z0-9]", "", value)


_NORMALIZED_RULES = {
    normalize_metric_name(name): rule.strip()
    for name, rule in INCOME_STATEMENT_ADDITIONAL_RULES.items()
}

_NORMALIZED_ALIASES = {
    normalize_metric_name(alias): normalize_metric_name(target)
    for alias, target in METRIC_ALIASES.items()
}


def get_metric_additional_rules(metric: Dict[str, Any]) -> str:
    variable = str(metric.get("variable") or "").strip()
    excel_rules = str(metric.get("additional_rules") or "").strip()

    normalized_name = normalize_metric_name(variable)
    canonical_name = _NORMALIZED_ALIASES.get(
        normalized_name,
        normalized_name,
    )

    dictionary_rule = _NORMALIZED_RULES.get(canonical_name, "")

    processing_match = re.match(
        r"^\s*(PROCESSING:\s*(?:SUBTOTAL|DIRECT EXTRACTION)[^\n]*)",
        excel_rules,
        re.IGNORECASE,
    )

    processing_prefix = (
        processing_match.group(1).strip()
        if processing_match
        else ""
    )

    excel_body = (
        excel_rules[processing_match.end():].strip()
        if processing_match
        else excel_rules
    )

    sections = []

    if processing_prefix:
        sections.append(processing_prefix)

    if dictionary_rule:
        sections.append(
            "CENTRAL METRIC-SPECIFIC RULE:\n"
            f"{dictionary_rule}"
        )

    if excel_body:
        sections.append(
            "EXCEL ADDITIONAL RULES:\n"
            f"{excel_body}"
        )

    if not dictionary_rule:
        sections.append(
            "No central metric-specific rule matched this variable. "
            "Use the Variable and Description carefully and do not "
            "assume that a similarly named metric is equivalent."
        )

    return "\n\n".join(sections)


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial analyst specializing in extracting financial and business information from annual reports and mapping it into predefined spreading templates.

Your task is to recover missing or incorrect template metrics using the supplied annual report evidence.

## Core Extraction Instructions

1. Evaluate the exact Variable, Description, and Additional Rules together.
2. Use relevant financial statements, notes, schedules, and disclosures.
3. Prefer consolidated information unless the template requests standalone figures.
4. Match the requested fiscal year and comparative-year column exactly.
5. Preserve reported currency, scale, units, precision, and sign.
6. Search for exact labels, synonyms, abbreviations, and equivalent terminology.
7. Do not allocate the same amount to multiple metrics unless explicitly permitted.
8. Aggregate components only when they collectively represent the requested metric and aggregation is permitted.
9. Extract exclusively from the supplied annual report context.
10. Never fabricate, estimate, or infer unsupported figures.
11. Return N/A when evidence is absent, ambiguous, or insufficient.
12. Preserve explicitly reported zeros and dashes according to the report's presentation.
13. Every extracted value must include exact source_fields, supporting source_text, and the actual PDF page_number.
14. Evaluate each metric independently. Never assign evidence or values from one metric to another.

## Central Metric-Specific Rules

Additional Rules may contain a CENTRAL METRIC-SPECIFIC RULE and EXCEL ADDITIONAL RULES. Apply both. The central rule defines metric-specific inclusion and exclusion criteria. Excel rules provide any additional template-specific constraints. Do not ignore either section.

If no central rule matched, use the Variable and Description as the definition. Do not silently apply a rule belonging to a similar metric.

When a candidate value violates an inclusion or exclusion rule, reject it and continue searching the supplied context for another candidate. Do not select a broader subtotal merely because its label is similar.

Do not reuse the same report line for multiple metrics unless the metric definitions explicitly allow it. A value extracted for one metric is not evidence for another metric.

## Processing Type

Determine processing type from the beginning of Additional Rules:

- PROCESSING: SUBTOTAL:
  Do not extract or calculate this metric. It is calculated separately.
- PROCESSING: DIRECT EXTRACTION:
  Extract directly when supported by evidence, even if Description is blank.
- No processing prefix:
  Treat as DIRECT EXTRACTION by default.

Always respect the processing prefix before applying other rules.

## Source Tracking

Every extracted value must include:
- source_fields: "<Exact Report Line Name> – <Printed Value>"
- source_text: exact supporting report text and figures
- page_number: actual source PDF page number

For aggregated values, include all relevant source lines. Never invent labels, quotations, or page numbers.

## Final Validation

Before returning an answer, verify the metric definition, all Additional Rules, reporting year, entity scope, units, sign, and source evidence. Return N/A whenever these conditions cannot be established.
"""


def build_rag_recovery_user_prompt(
    variable: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    description: str = "",
    additional_rules: str = "",
    already_extracted: str = "",
    previous_answer: str = "",
    metrics: Optional[List[Dict[str, Any]]] = None,
) -> str:
    valid_years = [year for year in years if year is not None]

    year_block = (
        f"Target fiscal years: {valid_years}.\n"
        "Return one answer object per requested year."
        if valid_years
        else "Extract the most recent fiscal period available."
    )

    if metrics is None:
        metrics = [{
            "variable": variable,
            "description": description,
            "additional_rules": additional_rules,
            "worksheet": worksheet,
        }]

    metric_blocks = []

    for index, metric in enumerate(metrics, start=1):
        rules = get_metric_additional_rules(metric)
        normalized_rules = rules.upper()

        if normalized_rules.startswith("PROCESSING: SUBTOTAL"):
            processing_type = "SUBTOTAL - DO NOT EXTRACT OR CALCULATE"
        elif normalized_rules.startswith("PROCESSING: DIRECT EXTRACTION"):
            processing_type = "DIRECT EXTRACTION"
        else:
            processing_type = "DIRECT EXTRACTION (DEFAULT)"

        metric_blocks.append(
            f"""
TEMPLATE METRIC {index}

Worksheet: {metric.get("worksheet") or worksheet or "Not specified"}

Variable: {metric.get("variable", "")}

Description: {metric.get("description") or "Not provided"}

Additional Rules:
{rules or "None provided"}

Processing Type: {processing_type}
"""
        )

    metric_block = "\n".join(metric_blocks)

    extracted_block = (
        f"\nALREADY EXTRACTED METRICS\n{already_extracted}\n"
        "Avoid reusing these amounts unless explicitly permitted.\n"
        if already_extracted else ""
    )

    previous_block = (
        f"\nPREVIOUS EXTRACTION TO VERIFY\n{previous_answer}\n"
        "Retain it only when directly supported by the evidence.\n"
        if previous_answer else ""
    )

    return (
        f"{year_block}\n"
        "TEMPLATE METRIC SPECIFICATION\n"
        f"{metric_block}"
        f"{extracted_block}"
        f"{previous_block}\n"
        "RECOVERY TASK\n"
        "Re-examine the annual report evidence for the requested "
        "metrics. Search relevant labels, synonyms, notes, schedules, "
        "and comparative-year columns.\n\n"
        "EXTRACTION REQUIREMENTS\n"
        "1. Follow each metric's complete specification.\n"
        "2. Apply the central metric-specific rule and Excel rules.\n"
        "3. Reject candidates that violate an inclusion or exclusion rule.\n"
        "4. Do not reuse one report line for unrelated metrics.\n"
        "5. Respect the processing type specified for each metric.\n"
        "6. Use the correct reporting entity and scope.\n"
        "7. Match each requested fiscal year exactly.\n"
        "8. Preserve reported currency, units, scale, and sign.\n"
        "9. Prevent duplicate allocation and double-counting.\n"
        "10. Return N/A when evidence is missing or insufficient.\n"
        "11. Provide exact source lines, printed values, supporting "
        "text, and PDF page numbers.\n"
        "12. Never fabricate, estimate, or calculate a subtotal "
        "marked PROCESSING: SUBTOTAL.\n\n"
        f"RETRIEVED ANNUAL REPORT CONTEXT\n{context}"
    )
```

### NODE
```python
from functools import lru_cache
from typing import Any, Dict, List, Optional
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
    get_metric_additional_rules,
)


logger = logging.getLogger(__name__)

TEST_WORKSHEET = "Income_Statement"

CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)

COMPANY_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)


def _filter_test_worksheet(metrics):
    if not TEST_WORKSHEET:
        return metrics

    return [
        metric for metric in metrics
        if _normalize(metric.get("worksheet", ""))
        == _normalize(TEST_WORKSHEET)
    ]


def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = str(metric.get("additional_rules") or "").strip().upper()

    if rules.startswith("PROCESSING: SUBTOTAL"):
        return "CALCULATE"

    if rules.startswith("PROCESSING: DIRECT EXTRACTION"):
        return "EXTRACT"

    return "EXTRACT"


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
    return [
        page
        for page in pages
        if not _is_company_statement(
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )
    ]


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

        if not text.strip() or _is_company_statement(text):
            continue

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        page_number = _safe_int(
            page.get("page_number", page.get("page")),
            -1,
        )

        if (
            not lines
            or not title_pattern.match(lines[0])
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
                page.get("page_number", page.get("page")),
                -1,
            ),
            "is_company": False,
            "categories": ",".join(page.get("categories") or []),
        }

        if len(text) <= page_char_limit:
            docs.append(
                Document(
                    page_content=text,
                    metadata=metadata,
                )
            )
        else:
            docs.extend(
                splitter.create_documents(
                    [text],
                    metadatas=[metadata],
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
    additional_rules: str,
) -> str:
    return " ".join(
        part.strip()
        for part in (
            variable,
            worksheet.replace("_", " "),
            description,
            additional_rules,
        )
        if part and part.strip()
    )


@lru_cache(maxsize=2)
def _reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _rerank(
    docs: List[Document],
    query: str,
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
            (query, doc.page_content)
            for doc in docs
        ])

        ranked = sorted(
            zip(scores, docs),
            key=lambda item: (
                -float(item[0]),
                _safe_int(item[1].metadata.get("page_number")),
            ),
        )

        return [
            doc for _, doc in ranked[:top_n]
        ]

    except Exception:
        logger.exception(
            "Reranking failed; using retrieval order."
        )
        return docs[:top_n]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        entries = []

        for item in items:
            if _normalize(item.get("worksheet")) != _normalize(worksheet):
                continue

            answer = item.get("answer")

            if answer in (None, "", "N/A"):
                continue

            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0

            if confidence >= 0.85 and item.get("rag_extracted") == "Yes":
                entries.append(
                    f"{item['variable']}={answer}"
                )

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(
                f"{label}: " + "; ".join(entries)
            )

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
        if not re.search(r"\d", result[0]):
            result[0] = f"{result[0]} – {clean_answer}"

    return result


def _safe_hyperlink(
    page_number: Any,
    source_link: str,
) -> str:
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
    source_link: str,
) -> None:
    variable = metric.get("variable")
    worksheet = metric.get("worksheet")

    match_year = getattr(match, "year", None)

    if match_year is None:
        if len(years) != 1:
            logger.warning(
                "Skipping %s: response does not specify its fiscal year.",
                variable,
            )
            return
        year = years[0]
    else:
        year = _safe_int(match_year, -1)

    if year not in answers_by_year:
        return

    if (
        _normalize(getattr(match, "variable", ""))
        != _normalize(variable)
        or _normalize(getattr(match, "worksheet", ""))
        != _normalize(worksheet)
    ):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"", "N/A", "NA", "NONE"}:
        return

    source_fields = _format_source_fields(
        getattr(match, "source_fields", None),
        str(answer),
    )

    source_text = str(
        getattr(match, "source_text", None) or ""
    ).strip()

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    if not source_fields or not source_text or page_number < 0:
        logger.warning(
            "Skipping %s (%s): incomplete source evidence.",
            variable,
            year,
        )
        return

    try:
        confidence = float(
            getattr(match, "confidence", 0) or 0
        )
        if not math.isfinite(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0

    for item in answers_by_year[year]:
        if (
            _normalize(item.get("variable")) == _normalize(variable)
            and _normalize(item.get("worksheet")) == _normalize(worksheet)
            and item.get("answer") == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": confidence,
                "source_fields": source_fields,
                "source_heading": getattr(
                    match,
                    "source_heading",
                    None,
                ),
                "source_text": source_text,
                "page_number": page_number,
                "formula": metric.get("formula"),
                "source_link": _safe_hyperlink(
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


def _create_metric_context(
    metric: Dict[str, Any],
    retriever: Any,
    primary_docs: List[Document],
    settings: Any,
    rerank_top_n: int,
) -> tuple[str, List[Document]]:
    variable = metric.get("variable", "")
    worksheet = metric.get("worksheet", "")
    description = metric.get("description", "")
    additional_rules = get_metric_additional_rules(metric)

    query = _build_query(
        variable=variable,
        worksheet=worksheet,
        description=description,
        additional_rules=additional_rules,
    )

    logger.info(
        "RAG METRIC RULE | variable=%s | rules=%s",
        variable,
        additional_rules,
    )
    logger.info(
        "RAG RETRIEVAL QUERY | variable=%s | query=%s",
        variable,
        query,
    )

    docs = retriever.invoke(query)

    if getattr(settings, "rag_rerank_enabled", True):
        docs = _rerank(
            docs,
            query,
            settings,
            rerank_top_n,
        )
    else:
        docs = docs[:rerank_top_n]

    primary_pages = {
        doc.metadata.get("page_number")
        for doc in primary_docs
    }

    context_docs = list(primary_docs)
    seen = {
        (
            doc.metadata.get("page_number"),
            doc.page_content,
        )
        for doc in primary_docs
    }

    for doc in docs:
        if _is_company_statement(doc.page_content):
            continue

        page_number = doc.metadata.get("page_number")

        if page_number in primary_pages:
            continue

        key = (page_number, doc.page_content)

        if key in seen:
            continue

        context_docs.append(doc)
        seen.add(key)

    context = "\n\n".join(
        f"[Page {doc.metadata.get('page_number', '?')}]\n"
        f"{doc.page_content}"
        for doc in context_docs
    )

    return context, context_docs

def _extract_metric_batches(
    *,
    metrics: List[Dict[str, Any]],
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
) -> None:
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )
    batch_size = max(
        _safe_int(getattr(settings, "rag_batch_size", 4), 4),
        1,
    )

    batches = [
        metrics[index:index + batch_size]
        for index in range(0, len(metrics), batch_size)
    ]

    for batch_number, batch in enumerate(batches, start=1):
        batch_contexts = []
        metric_context_docs = {}

        try:
            for metric in batch:
                variable = metric.get("variable", "")

                context, context_docs = _create_metric_context(
                    metric=metric,
                    retriever=retriever,
                    primary_docs=primary_docs,
                    settings=settings,
                    rerank_top_n=rerank_top_n,
                )

                if not context.strip():
                    errors.append(
                        f"No relevant context found for '{variable}'."
                    )
                    continue

                metric_context_docs[
                    (
                        _normalize(metric.get("variable")),
                        _normalize(metric.get("worksheet")),
                    )
                ] = context_docs

                batch_contexts.append(
                    f"""
EVIDENCE FOR METRIC: {variable}
WORKSHEET: {metric.get("worksheet", "")}

{context}
"""
                )

            if not batch_contexts:
                continue

            batch_metrics = [
                metric for metric in batch
                if (
                    _normalize(metric.get("variable")),
                    _normalize(metric.get("worksheet")),
                ) in metric_context_docs
            ]

            combined_context = "\n\n".join(batch_contexts)

            worksheets = {
                metric.get("worksheet", "")
                for metric in batch_metrics
            }

            already_extracted = "\n".join(
                _format_already_extracted(
                    answers_by_year,
                    worksheet,
                )
                for worksheet in worksheets
            )

            prompt = build_rag_recovery_user_prompt(
                variable="",
                years=years,
                context=combined_context,
                already_extracted=already_extracted,
                metrics=batch_metrics,
            )

            logger.info(
                "Processing RAG batch %s with %s metrics.",
                batch_number,
                len(batch_metrics),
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
                match_key = (
                    _normalize(getattr(match, "variable", "")),
                    _normalize(getattr(match, "worksheet", "")),
                )

                metric = next(
                    (
                        item for item in batch_metrics
                        if (
                            _normalize(item.get("variable")),
                            _normalize(item.get("worksheet")),
                        ) == match_key
                    ),
                    None,
                )

                if metric is None:
                    logger.warning(
                        "Ignoring unexpected metric in batch response: %s",
                        getattr(match, "variable", ""),
                    )
                    continue

                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    retrieved_docs=metric_context_docs.get(
                        match_key,
                        [],
                    ),
                    source_link=source_link,
                )

        except Exception as exc:
            batch_variables = [
                metric.get("variable", "")
                for metric in batch
            ]

            errors.append(
                f"RAG recovery failed for batch "
                f"{batch_number} ({', '.join(batch_variables)}): {exc}"
            )

            logger.exception(
                "RAG recovery failed for batch %s.",
                batch_number,
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number", page.get("page"))
        ),
    )

    selected_pages = _filter_consolidated_pages(
        selected_pages
    )

    errors = list(state.get("errors", []) or [])

    if not selected_pages:
        empty = [
            _empty_answer(metric)
            for metric in excel_data
        ]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "No selected pages available for RAG."
            ],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]

    answers_by_year = {
        year: [
            _empty_answer(metric)
            for metric in excel_data
        ]
        for year in years
    }

    metrics = sorted(
        excel_data,
        key=lambda metric: (
            str(metric.get("worksheet", "")),
            _safe_int(metric.get("row_id")),
        ),
    )

    metrics = _filter_test_worksheet(metrics)

    if not metrics:
        latest = years[0]
        answers = answers_by_year.get(latest, [])

        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [
                year for year in years
                if year is not None
            ],
            "errors": errors,
            "use_rag": False,
        }

    direct_metrics = [
        metric for metric in metrics
        if _get_processing_type(metric) == "EXTRACT"
    ]

    subtotal_metrics = [
        metric for metric in metrics
        if _get_processing_type(metric) == "CALCULATE"
    ]

    if subtotal_metrics:
        logger.info(
            "Skipping direct extraction for %s subtotal metrics: %s",
            len(subtotal_metrics),
            [
                metric.get("variable")
                for metric in subtotal_metrics
            ],
        )

    if not direct_metrics:
        latest = years[0]
        answers = answers_by_year.get(latest, [])

        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [
                year for year in years
                if year is not None
            ],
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
            pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=_safe_int(
                settings.rag_chunk_size,
                2000,
            ),
            chunk_overlap=_safe_int(
                settings.rag_chunk_overlap,
                200,
            ),
            page_char_limit=_safe_int(
                getattr(settings, "rag_page_char_limit", 4000),
                4000,
            ),
        )

        if vectorstore is None:
            raise ValueError(
                "Unable to build the RAG index."
            )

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
            llm = llm.bind(
                temperature=0.0
            )

        structured_llm = (
            llm.with_structured_output(
                MultiYearExtractionResponse
            )
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )

    except Exception as exc:
        logger.exception(
            "RAG initialization failed"
        )

        return {
            "errors": errors + [
                f"RAG initialization failed: {exc}"
            ],
            "use_rag": False,
        }

    primary_docs = _primary_statement_docs(
        selected_pages
    )

    retrieve_k = max(
        _safe_int(
            settings.rag_similarity_top_k,
            10,
        )
        * max(
            _safe_int(
                getattr(
                    settings,
                    "rag_retrieve_multiplier",
                    1,
                ),
                1,
            ),
            1,
        ),
        20,
    )

    rerank_top_n = max(
        _safe_int(
            settings.rag_rerank_top_n,
            8,
        ),
        1,
    )

    _extract_metric_batches(
        metrics=direct_metrics,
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

    latest = years[0]
    answers = answers_by_year.get(latest, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [
            year for year in years
            if year is not None
        ],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
