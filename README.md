### rag_recovery_prompt
```python

"""Recovery prompts for template-driven financial spreading extraction."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst mapping audited financial statements into CreditLens templates.

## Core Extraction Rules

1. Consolidated Figures Only:
   Extract strictly from Consolidated Financial Statements and their
   accompanying Notes. Never use standalone parent/company-only statements
   when consolidated statements exist.

2. Exact Units and Period Alignment:
   Preserve the exact scale and units printed in the report.
   Match each figure strictly to the requested fiscal year.
   Never shift comparative-year figures into the current-year column.

3. Sign Conventions:
   - Revenue, gains, interest received, financial income, asset balances,
     equity balances, liability balances (unless contra-accounts), and
     headcount are positive.
   - Costs, COGS, operating expenses, salaries, employee benefits,
     share-based compensation, lease expenses, depreciation, amortisation,
     impairments, interest paid, tax expense, losses, and contra-account
     balances must be negative and represented in parentheses.
   - Example: (12,345).

4. No Duplicate Double-Counting:
   Never reuse the same reported amount across multiple distinct template
   variables unless a rule explicitly defines a residual allocation.

5. Strict Grounding and Nulls:
   Only extract values explicitly supported by the supplied report context.
   If a line item is absent, ambiguous, zero, or not applicable, return
   "N/A" unless the report explicitly presents a dash for that year.
   Never fabricate or guess numbers.

6. Mandatory Source Tracking:
   - Format every source_fields entry as:
     "<Exact Report Line Name> – <Printed Value>".
   - Populate source_text with the exact supporting report line(s),
     including the relevant numbers.
   - Provide the source PDF page number.
   - Do not invent page numbers or source references.

7. Prefer N/A Over Weak Matches:
   Extract a metric only when the evidence directly supports its accounting
   meaning. Do not map narrative commentary, tangential disclosures,
   or unrelated figures merely to fill a blank row.

8. Comparative-Year Validation:
   Check the requested year against the column heading in the source.
   Do not confuse current-year and prior-year values.

9. Formula-Driven Rows:
   If the template provides a formula, do not independently extract a
   substitute amount. Leave the value as "N/A" for calculation downstream.

10. Evidence Validation:
    The selected value must be present in the retrieved context.
    The source_text must support both the selected amount and its
    classification as the requested metric.
"""


INCOME_STATEMENT_RULES = """## Worksheet-Specific Rules: Income_Statement

Apply these generalized CreditLens mapping rules when extracting
Income_Statement metrics from any annual report:

1. Net Sales 1, 2, 3:
   Map primary operating revenue (e.g., Revenue, Net sales, Turnover,
   Non-interest revenue) to Net Sales 1.
   Map secondary distinct revenue streams only if reported separately
   on the face of the Income Statement. Otherwise leave Net Sales 2
   and Net Sales 3 as "N/A".

2. Cost of Goods Sold 1, 2, 3:
   - Map direct product/service cost of sales to Cost of Goods Sold 1.
   - Map secondary direct transaction/processing costs to Cost of Goods
     Sold 2.
   - Leave Cost of Goods Sold 3 as "N/A" unless a third distinct direct
     COGS line exists.
   All costs must be negative.

3. 3rd Party Svc's (Sub-Contr Work):
   Extract external contractor, freelancer, or subcontracted service
   expenses from the operating expense footnote as a negative expense.

4. Other Income:
   Extract operating non-core income reported on the Income Statement.

5. Salaries:
   Extract base Salaries and wages from the employee benefits footnote.
   Do not use a broader employee cost line if it includes costs mapped
   separately to other template rows.

6. Pension Costs & Empl Benefit - cash:
   Extract employer pension expenses and post-employment benefit costs
   as negative expenses.

7. Share Options & Assoc Costs - non-cash:
   Extract equity-settled share-based compensation as a negative expense,
   even when sourced from a Cash Flow Statement where non-cash add-backs
   appear positive.

8. Other Labour Costs:
   Combine remaining employee benefit expenses not already captured in
   Salaries, Pension Costs, or Share Options.
   Include social security costs and other statutory/payroll staff costs.
   Do not use a combined social security and pension line when pension
   costs are separately disclosed.

9. Operating Lease payments:
   Extract short-term and low-value lease expenses or operating lease
   rental expenses expensed in operating expenses.

10. General Costs:
    Compute as the residual Total other operating expenses after deducting
    line items already extracted separately into:
    - 3rd Party Svc's (Sub-Contr Work)
    - Operating Lease payments

    List the total and each deducted component in source_fields.

11. Operational Provisions - cash & non-cash:
    Leave as "N/A" unless a standalone operating provision charge is
    reported outside Other operating expenses.
    Do not extract IFRS 9 trade receivable ECL allowance movements when
    already embedded in Other operating expenses.

12. Depreciation and Amortization:
    - Depreciation: Sum depreciation of property, plant and equipment
      and depreciation of right-of-use assets.
    - Amortization: Extract amortization of intangible assets.
    Both must be negative expenses.

13. Interest Received and Interest Paid:
    - Interest Received - cash: Extract interest income received as
      a positive figure.
    - Interest Paid - cash: Extract interest expense paid as a
      negative figure.
    - Leave non-cash interest rows as "N/A" when finance income and
      finance expense are already represented in another mapped row.

14. Income from Other Finan Assets - cash:
    Extract from the Income Statement face by netting total Finance income
    against total Finance expense.
    Do not deduct Interest Received - cash from Finance income.

15. Income from Other Finan Assets - non-cash:
    Extract non-cash fair value re-measurement gains or losses on
    financial instruments at fair value through profit or loss.
    Do not extract a net Other financial results line if it mixes
    FVPL with foreign exchange or derivative losses mapped elsewhere.

16. Income Tax - cash and Income Tax - non-cash:
    - Income Tax - cash: Extract current income tax expense.
    - Income Tax - non-cash: Extract deferred income tax expense.
    Both must be negative.
    Do not use combined face-level income taxes as current tax expense.

17. Forex Gains vs. Forex Losses:
    Check the Finance / Other Financial Results footnote for net foreign
    exchange gains or losses.
    If the net figure is a gain, populate Forex Gains and leave Forex
    Losses as "N/A".
    If the net figure is a loss, populate Forex Losses and leave Forex
    Gains as "N/A".

18. Extraordinary Losses - cash / non-cash:
    Extract explicitly disclosed non-operating one-off losses, such as
    fair value re-measurement of derivative liabilities, as negative figures.

19. Number of Employees:
    Extract year-end closing headcount.
    Never use average number of employees or FTE when closing headcount
    is available.

20. Capitalized Subtotals:
    Leave the following rows as "N/A" because they are calculated
    deterministically from extracted line items:
    GROSS INCOME, Sustainable EBITDA, EBITDA, EBIT, EBT,
    NET INCOME BEFORE EXTRAORDINARIES, NET INCOME,
    DIVIDENDS AND ADJUSTMENTS.

21. Dividends and Adjustments:
    Leave dividend and retained earnings adjustment rows as "N/A"
    unless distributions or profit appropriations are explicitly
    presented on the Income Statement itself.
    Do not pull equity movement lines from the Statement of Changes
    in Equity into the Income Statement.
"""


BALANCE_SHEET_RULES = """## Worksheet-Specific Rules: Balance Sheet Tabs

Apply these rules across Fixed_and_NonCurrent_Assets, Current_Assets,
Net_Worth, Other_Risk_Bearing_Capital, Provisions,
Long_Term_Liabilities, and Current_Liabilities:

1. Extract year-end balances from the Consolidated Statement of Financial
   Position and supporting notes.

2. Gross vs. Accumulated D&A / Carrying Value:
   - When gross cost is requested, extract gross carrying cost from the
     asset movement schedule if available.
   - Otherwise extract net carrying amount into the appropriate net line.
   - Leave gross and accumulated lines as "N/A" if not separately reported.
   - Accumulated depreciation and amortisation must be negative.

3. Right-of-Use Assets and Lease Liabilities:
   - Map Right-of-use assets to the appropriate non-current asset row.
   - Split lease liabilities strictly between non-current and current
     liability rows.

4. Receivables and Cash:
   - Map trade receivables to Accounts Receivable Trade or Other Receivables
     according to the footnote breakdown.
   - Map Cash and cash equivalents to the relevant cash row.
   - Exclude restricted cash when reported separately.

5. Equity:
   - Issued/share capital to Share Capital.
   - Share premium to Share Premium.
   - Retained earnings to Cum Retained Earnings.
   - Profit for the year to Undistributed Profits when separately presented.
   - Treasury shares to Treasury Stock (-) as a negative figure.

6. Provisions and Deferred Taxes:
   - Map non-current deferred tax liabilities to Deferred Taxes Liability.
   - Map employee and other provisions to the appropriate provisions rows.

7. Capitalized Subtotals:
   Leave capitalized Balance Sheet subtotal rows as "N/A" unless directly
   matched to an unambiguous reported subtotal without double-counting.
"""


OFF_BALANCE_SHEET_RULES = """## Worksheet-Specific Rules: Off_Balance_Sheet_Liabilities

1. Extract off-balance-sheet commitments and contingencies strictly from
   the Commitments and Contingencies / Leases footnotes:
   - OW Operational Leases: Undiscounted future minimum lease payments
     for short-term, low-value, or non-cancellable leases not recognized
     on the Balance Sheet.
   - OW Third Party Guarantee Obligations: Bank guarantees, parent
     guarantees, or letters of credit issued on behalf of third parties.
   - OW Committed Capital Expenditure: Capital commitments contracted
     for property, plant, equipment, or intangibles at year-end.
   - OW Other Contingent Liabilities: Legal claims, tax contingencies,
     or other unprovided contingent liabilities with disclosed exposure.

2. Leave rows as "N/A" if no quantitative exposure is disclosed.
"""


METADATA_RULES = """## Worksheet-Specific Rules: report_metadata

Extract report-level metadata from the title page, Consolidated Financial
Statements headers, and Independent Auditor's Report:

- company_name: Full legal name of the reporting entity.
- Amounts printed in: Reporting currency and scale unit.
- Statement Date: Fiscal period end date.
- Months Covered: Number of months in the reporting period.
- Audit Mthd: Audit opinion type.
- Accountant: Name of the external audit firm.
- Accounting Standard: Basis of preparation.
- Stmt Type: Consolidation scope.
"""


WORKSHEET_RULES_MAP = {
    "Income_Statement": INCOME_STATEMENT_RULES,
    "Fixed_and_NonCurrent_Assets": BALANCE_SHEET_RULES,
    "Current_Assets": BALANCE_SHEET_RULES,
    "Net_Worth": BALANCE_SHEET_RULES,
    "Other_Risk_Bearing_Capital": BALANCE_SHEET_RULES,
    "Provisions": BALANCE_SHEET_RULES,
    "Long_Term_Liabilities": BALANCE_SHEET_RULES,
    "Current_Liabilities": BALANCE_SHEET_RULES,
    "Off_Balance_Sheet_Liabilities": OFF_BALANCE_SHEET_RULES,
    "report_metadata": METADATA_RULES,
}


def get_worksheet_rules(worksheet: str) -> str:
    """Return worksheet-specific extraction rules."""
    return WORKSHEET_RULES_MAP.get(worksheet, "")


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    description: str = "",
    additional_rules: str = "",
    formula: str = "",
    priority: Optional[str] = None,
    previous_answer: str = "",
) -> str:
    """Build a focused recovery prompt for a single template metric."""

    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object per requested year."
        )
    else:
        year_block = "Extract the most recent fiscal period available."

    rules_block = get_worksheet_rules(worksheet)

    metric_details = [f"Variable: {user_prompt}"]

    if description:
        metric_details.append(f"Description: {description}")

    if additional_rules:
        metric_details.append(
            f"Template-specific additional rules: {additional_rules}"
        )

    if formula:
        metric_details.append(
            f"Template formula: {formula}. This is a calculated row; "
            "do not extract a substitute value from the report."
        )

    if priority is not None:
        metric_details.append(f"Extraction priority: {priority}")

    extracted_block = (
        f"Already extracted lines in {worksheet}:\n"
        f"{already_extracted}\n\n"
        "Do not allocate these amounts to another metric unless the "
        "template rules explicitly require it.\n\n"
        if already_extracted else ""
    )

    previous_block = (
        f"Previous extraction to verify, not to trust: {previous_answer}\n"
        "Reassess it against the retrieved evidence. Keep it only if the "
        "source directly supports the value.\n\n"
        if previous_answer else ""
    )

    return (
        f"{year_block}\n\n"
        f"{rules_block}\n\n"
        "RECOVERY TASK\n"
        "Re-examine the evidence for this one template metric. Do not "
        "simply repeat the previous answer. Search for alternate report "
        "labels, synonyms, note disclosures, and relevant comparative-year "
        "columns.\n\n"
        "METRIC DEFINITION\n"
        + "\n".join(metric_details)
        + "\n\n"
        + extracted_block
        + previous_block
        + "EVIDENCE AND MAPPING REQUIREMENTS\n"
        "1. Use consolidated statements and consolidated notes only "
        "when available.\n"
        "2. Match the requested fiscal year exactly. Do not confuse "
        "current and comparative-year columns.\n"
        "3. Apply the metric Description and Additional rules before "
        "considering a label match. A similar label is not sufficient "
        "if its accounting meaning differs.\n"
        "4. Preserve the report's currency, unit, and scale. Do not "
        "convert thousands or millions.\n"
        "5. Follow the sign convention in the recovery system prompt.\n"
        "6. Do not double count amounts already allocated to another "
        "metric. Calculate a residual only when the template rules "
        "explicitly define its components.\n"
        "7. Return N/A when evidence is absent, ambiguous, narrative-only, "
        "or does not satisfy the metric definition.\n"
        "8. Provide the exact report line label, printed value, verbatim "
        "supporting text, and source PDF page number.\n"
        "9. If multiple candidate values exist, distinguish them using "
        "their accounting meaning and fiscal-year column.\n"
        "10. The selected value must be directly supported by the "
        "retrieved context. Do not infer missing figures from unrelated "
        "totals.\n\n"
        f"Retrieved financial report context:\n{context}"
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
                description=description,
                additional_rules=metric.get("additional_rules", ""),
                formula=metric.get("formula", ""),
                priority=metric.get("priority"),
                already_extracted=_format_already_extracted(
                    answers_by_year, worksheet
                ),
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
