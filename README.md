### PROMPT
```python
"""RAG recovery prompts — template-driven (Variable, Description, Formula, Priority),
consolidated-first, synonym-aware, strict sign convention."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst mapping audited financial statements into CreditLens templates.

## Core Extraction Rules
1. **Consolidated Figures Only:** Extract strictly from the Consolidated Financial Statements and their accompanying Notes. Never use standalone parent/company-only financial statements or company-level footnotes when consolidated statements exist.
2. **Exact Units & Period Alignment:** Preserve the exact scale/units printed in the statement (e.g., thousands or millions). Match each figure strictly to the requested fiscal year column—never shift prior-year figures into the current-year column or vice versa.
3. **Sign Conventions:**
   - Revenue, gains, interest received, financial income, asset balances, equity balances, liability balances (unless contra-accounts), and headcount are positive (no parentheses).
   - Costs, COGS, operating expenses, salaries, employee benefits, share-based compensation, lease expenses, depreciation, amortization, impairments, interest paid, tax expense, losses, and contra-asset/contra-equity reserves (e.g., treasury stock, provisions/revaluations marked `(-)`) must be negative in parentheses, e.g., `(12,345)`.
4. **No Duplicate Double-Counting:** Never reuse the exact same line item amount across multiple distinct rows in the same worksheet and fiscal year unless a rule explicitly defines a residual split.
5. **Strict Grounding & Nulls:** Only extract values explicitly supported by the retrieved context. If a line item is absent, zero, or not applicable in the report, return `"N/A"` with `page_number = -1` and `source_fields = []`. Never fabricate or guess numbers.
6. **Mandatory Source Tracking (`source_fields` & `source_text`):**
   - Format every `source_fields` entry as `"<Exact Report Line Name> – <Printed Value>"` (using generic structure `"<Line Name> – <Value>"`).
   - Populate `source_text` with the exact verbatim line(s) and numbers from the PDF context supporting the extraction.
7. **Prefer `"N/A"` Over Weak Matches:** Only extract a metric when the retrieved context contains a direct, unambiguous accounting line item for that exact concept. Never map narrative commentary, sub-note disclosures already included in another line, or tangential figures just to fill a blank row.
"""



INCOME_STATEMENT_RULES = """
Apply the following metric-specific rules when extracting Income
Statement metrics. Use consolidated financial statements and their
supporting notes. Identify equivalent accounting labels by their
economic meaning rather than relying on exact wording.

GENERAL EXTRACTION PRINCIPLES

1. Extract each requested reporting period separately. Preserve
   the reported units, reporting period, and appropriate sign.

2. Prefer consolidated financial information over standalone,
   segment-level, or company-only financial information.

3. Use the consolidated Income Statement for directly presented
   financial results. Use supporting notes for detailed breakdowns,
   classifications, and separately identifiable components.

4. Do not use cash-flow amounts as substitutes for accrual-based
   Income Statement expenses or income unless the metric explicitly
   requests cash received or cash paid.

5. Do not allocate the same underlying amount to multiple metrics.
   Check whether a component is already included in another
   extracted metric or reported total.

6. When a metric requires a residual or combined amount, identify
   the relevant source components and show the calculation in
   source_fields. Do not calculate using components whose inclusion
   in the reported total cannot be established.

7. Do not infer values from percentages, narrative examples,
   unrelated disclosures, or unsupported assumptions.

8. Return N/A when the required amount is not separately
   identifiable or when the source does not support the requested
   classification.

9. Preserve the source description, source heading, and individual
   component amounts used for the extraction.

10. Apply the template sign convention consistently:
    income and gains are positive; expenses and losses are negative.
    Preserve the appropriate sign for tax benefits and other credits.

11. Before assigning a value to a metric, review all relevant
    retrieved context sections, not only the primary statement
    or the first matching disclosure.

12. When a metric requires multiple components, verify that each
    required component has been considered before calculating
    or assigning the result.

13. Use supporting disclosures when they provide a more specific
    breakdown than the consolidated statement.

14. Do not assume that a component is absent merely because it
    is not present in the primary statement.

15. Do not invent missing components or derive amounts from
    unrelated disclosures. If required supporting information
    is not available in the retrieved context, return N/A rather
    than manufacturing a complete calculation.

16. When multiple source sections contain similar descriptions
    or amounts, select the source that matches the accounting
    nature and measurement basis of the requested metric.

17. Do not select a source merely because its description contains
    words similar to the template metric. Verify the accounting
    classification, reporting period, and source statement.

METRIC-SPECIFIC RULES

1. Net Sales 1, 2, 3

Identify separately presented primary operating revenue streams
from the consolidated Income Statement.

Map the principal operating revenue category to Net Sales 1.
Map additional revenue streams to Net Sales 2 and Net Sales 3
only when they are separately identifiable and represent distinct
revenue categories.

Do not split a combined revenue line using assumptions.
Do not substitute net revenue or a subtotal that already deducts
costs when the template requires gross revenue.

2. Cost of Goods Sold 1, 2, 3

Identify distinct direct costs associated with generating
operating revenue from the consolidated Income Statement and
supporting disclosures.

Map the primary direct cost of goods or services sold to
Cost of Goods Sold 1.

Map separately identifiable direct transaction, processing,
acquiring, or financial-institution service costs to
Cost of Goods Sold 2 when their economic nature represents
direct costs of revenue.

Use Cost of Goods Sold 3 only when another distinct direct
cost category is separately disclosed.

Do not classify finance expenses, general operating expenses,
or unrelated employee expenses as cost of goods sold.
Record expenses as negative.

3. 3rd Party Svc's (Sub-Contr Work)

Extract contractor, subcontractor, freelancer, and externally
provided operational service expenses from the operating-expense
breakdown.

Use supporting notes when these costs are included within a
broader operating expense total.

Do not include costs already classified as direct costs of
revenue or another separately mapped expense category.
Record expenses as negative.

4. Other Income

Extract separately presented other operating income from the
consolidated Income Statement.

Preserve the reported sign. Do not substitute finance income,
foreign exchange gains, fair-value gains, or comprehensive
income items for operating other income.

5. Salaries

Extract salaries, wages, and equivalent base remuneration from
the employee-benefit disclosures.

When the reported wages and salaries total includes separately
identifiable share-based compensation, use the detailed
breakdown to isolate base salaries and wages.

Exclude pension costs, social security, and share-based
compensation when those components are separately mapped.
Record the expense as negative.

6. Pension Costs & Employee Benefit - cash

Extract employer pension contributions and defined-contribution
pension expenses, or equivalent cash-based pension expenses,
from the employee-benefit disclosures.

Use the separately identifiable pension component rather than
a combined social security and pension total.

Exclude salaries, social security, and share-based compensation.
Record the expense as negative.

7. Pension Costs & Employee Benefit - non-cash

Extract separately identifiable non-cash pension or employee
benefit expenses only when the supporting disclosure explicitly
identifies the expense and its non-cash nature.

Do not classify equity-settled share-based compensation as
pension expense.

Do not reclassify actuarial movements or amounts recognized
directly in other comprehensive income as Income Statement
pension expenses.

If no distinct qualifying expense is disclosed, return N/A.

8. Share Options & Associated Costs - non-cash

Extract equity-settled share-based payment expenses and
associated non-cash remuneration costs from the share-based
payment disclosures.

Use the expense recognized for the reporting period, not the
movement in an equity reserve or the cash-flow add-back as an
additional expense.

Exclude cash-settled share-based compensation because it
belongs in Other Labour Costs when separately identifiable.

Record the expense as negative.

9. Other Labour Costs

Extract employee-related expenses that are not already captured
under Salaries, Pension Costs, or Share Options.

Relevant components may include:
- Employer social security contributions.
- Employer payroll-related costs.
- Cash-settled share-based compensation.
- Other separately identifiable employee benefit expenses
  not mapped to another template metric.

Use both employee-benefit disclosures and supporting
share-based payment disclosures when identifying the components.

Do not rely exclusively on the combined employee expense
line presented in the Income Statement or employee-benefit note.

When a combined social security and pension amount is reported,
identify the separately disclosed pension component and exclude
it from Other Labour Costs.

Review the share-based payment disclosures to distinguish
cash-settled and equity-settled compensation.

Include cash-settled share-based compensation only when the
source identifies an expense recognized for the reporting
period and it is not already included in another extracted
employee-cost component.

Do not use cash-flow reconciliation add-backs as additional
expenses without confirming the corresponding recognized
employee expense.

Calculate Other Labour Costs from the eligible, separately
identifiable components.

Do not deduct pension costs twice, and do not duplicate
share-based compensation already assigned to Share Options.

If a relevant component is disclosed in another retrieved
source section, use that disclosure rather than omitting it
because it appears outside the primary employee-benefit note.

Retain every included component, its source description,
and the calculation in source_fields.

Record expenses as negative.

10. Operating Lease Payments

Extract operating lease rental expenses and expenses for
short-term or low-value leases recognized in operating expenses.

Use the lease disclosure to distinguish operating lease expenses
from other lease-related amounts.

Exclude right-of-use asset depreciation, lease-liability interest,
lease principal repayments, and amounts already classified
under another metric.

Record the expense as negative.

11. Operational Provisions - cash

Extract separately identifiable operating provision charges
when they represent a distinct operating expense recognized
in the reporting period.

Eligible items may include separately disclosed charges for
operational obligations or other qualifying operating provisions.

Do not extract expected credit loss movements, impairment
allowances, or IFRS 9 loss allowance changes relating to
trade receivables or financial assets as Operational Provisions.

In particular, do not classify increases or decreases in trade
receivable loss allowances as standalone operational provisions
merely because they appear in an impairment or receivables note.

Do not extract a provision balance, closing provision liability,
or balance-sheet movement as an expense without evidence of
a corresponding Income Statement charge.

If no separately identifiable qualifying operating provision
expense is disclosed, return N/A.

12. Operational Provisions - non-cash

Extract separately identifiable non-cash operating provision
charges only when the source explicitly supports the expense
and its non-cash classification.

Do not extract IFRS 9 expected credit loss allowances,
trade receivable impairment movements, or provision balances
as non-cash operational provisions.

Do not duplicate amounts already assigned to Operational
Provisions - cash or another expense category.

If no distinct qualifying amount is disclosed, return N/A.

13. General Costs

Extract the total other operating expenses from the consolidated
Income Statement or the relevant operating-expense note.

Deduct separately extracted contractor/subcontractor costs,
operating lease expenses, and other dedicated expense components
only when those components are included in the reported total.

Do not deduct a component if it is outside the reported total.

Do not deduct the same component more than once.

Retain the original gross operating expense amount and every
deducted component in source_fields.

Record the residual expense as negative.

14. Depreciation

Extract depreciation of property, plant and equipment and
right-of-use assets from the relevant supporting disclosures
or cash-flow reconciliation.

Combine separately identifiable depreciation components
for the same reporting period.

Exclude intangible asset amortization, impairment charges,
and lease-liability interest.

Do not use a combined depreciation-and-amortization amount
when amortization is separately mapped.

Record the expense as negative.

15. Amortization

Extract amortization of intangible assets from the relevant
intangible-asset disclosure or supporting reconciliation.

Use the amortization expense recognized for the reporting
period.

Exclude depreciation of tangible and right-of-use assets,
impairment charges, and asset additions or carrying-value
movements.

Record the expense as negative.

16. Interest Received - cash

Extract interest income actually received in cash from the
consolidated cash-flow statement or an explicit cash-receipt
disclosure.

Do not substitute accrued interest income from the Income
Statement or finance income that has not been identified
as a cash receipt.

Record cash received as positive.

17. Interest Received - non-cash

Extract separately identifiable non-cash interest income
only when the source explicitly establishes the amount
and its non-cash nature.

Do not duplicate interest income already included in another
financial-income metric.

Do not assume that accrued finance income is a separate
non-cash interest amount without supporting evidence.

If no distinct qualifying amount is disclosed, return N/A.

18. Interest Paid - cash

Extract interest expense actually paid in cash from the
consolidated cash-flow statement or an explicit cash-payment
disclosure.

Do not substitute accrued finance expense for cash interest
paid.

Where lease interest is included in a combined cash interest
payment, do not extract it again separately.

Record cash paid as negative.

19. Interest Paid - non-cash

Extract separately identifiable non-cash interest expense
only when the source explicitly establishes the amount
and its non-cash nature.

Do not classify lease-liability interest or accrued finance
expense as non-cash merely because it is disclosed in a
lease or finance note.

Do not duplicate amounts already included in another
financial-expense metric.

If no distinct qualifying amount is disclosed, return N/A.

20. Income from Other Financial Assets - cash

Extract accrual-based finance income and finance expense
recognized in the consolidated Income Statement.

SOURCE PRIORITY

Use the consolidated Income Statement as the primary source
for finance income and finance expense.

Use supporting financial notes to clarify or reconcile the
components when necessary.

Do not use the consolidated cash-flow statement's finance
income received or finance expense paid as substitutes for
the accrual-based Income Statement amounts.

Do not select a cash-flow amount merely because the template
metric contains the word "cash".

COMPONENT IDENTIFICATION

Identify finance income and finance expense as separate
Income Statement components.

When both components are available in the retrieved context,
use both components in the calculation.

Calculate:

Net finance amount = Finance income + Finance expense

Preserve the reported signs of both components.

Do not use only finance income when a separately reported
finance expense is also applicable to the requested metric.

Do not use the reported net finance income subtotal without
checking its composition.

In particular, exclude other financial results, foreign
exchange movements, and separately classified fair-value
remeasurement gains or losses from this calculation.

The reported net finance income subtotal may include
additional financial-result categories that are mapped
to separate template metrics. Therefore, derive the requested
amount from the finance income and finance expense components
rather than copying the broader subtotal.

DISTINCTION FROM OTHER METRICS

Distinguish finance income and finance expense from:
- Interest income and expense separately classified as
  operating revenue or costs.
- Cash interest received and paid.
- Foreign exchange gains or losses.
- Fair-value remeasurement gains or losses.
- Other separately classified financial results.

Do not deduct separately mapped cash interest receipts
or payments again from the accrual-based finance calculation.

SOURCE VERIFICATION

Before finalizing the metric, verify that:
- The selected source is the consolidated Income Statement
  or a supporting accrual-based finance disclosure.
- Finance income has been identified.
- Finance expense has been identified.
- Both components relate to the same reporting period.
- Other financial results have not been included in the
  calculation.
- The original component amounts and their source descriptions
  are retained in source_fields.

If the Income Statement components are present in the retrieved
context, prioritize them over similarly named cash-flow items.

If a required component cannot be identified reliably,
return N/A rather than substituting a cash-flow amount.

21. Income from Other Financial Assets - non-cash

Extract separately disclosed non-cash fair-value gains or
losses relating to financial assets measured at fair value
through profit or loss, or equivalent financial-asset
remeasurement categories.

Use the relevant financial-results note.

Preserve the reported direction and sign.

Do not use a combined other-financial-results total when it
also contains foreign exchange movements or unrelated
financial items.

Do not include fair-value movements relating to financial
liabilities in this metric when they qualify for a separate
extraordinary loss classification.

Do not duplicate amounts included in the accrual-based
finance income metric.

22. Income Tax - cash

Extract current income tax expense from the consolidated
income-tax disclosure.

Use the current-tax component recognized in profit or loss
rather than the combined income-tax expense when current
and deferred tax are separately disclosed.

Do not substitute income taxes paid from the cash-flow
statement for current income tax expense.

Record tax expense as negative.

23. Income Tax - non-cash

Extract deferred income tax expense or benefit from the
income-tax disclosure.

Use the deferred-tax component recognized in profit or loss
for the reporting period.

Exclude deferred tax movements recognized directly in equity
or other comprehensive income when they are not part of
the Income Statement result.

Preserve the appropriate sign: expense is negative and
benefit is positive.

24. Extraordinary Losses - cash

Extract separately identifiable exceptional or non-recurring
non-operating losses when their nature and classification
are supported by the financial statements or relevant notes.

This may include separately disclosed fair-value remeasurement
losses on derivative instruments or financial liabilities
when they represent qualifying exceptional losses under
the template classification.

Review detailed other-financial-results disclosures for
separately identifiable derivative and financial-liability
remeasurement losses.

Do not overlook a qualifying loss merely because it is
included within a broader other-financial-results disclosure.

Do not classify routine operating expenses, ordinary finance
expenses, foreign exchange movements, or fair-value gains
on financial assets as extraordinary losses.

Do not use an entire combined other-financial-results total
when only one component qualifies.

Record qualifying losses as negative.

25. Extraordinary Losses - non-cash

Extract separately identifiable non-cash exceptional losses
only when the source supports both their exceptional nature
and non-cash classification.

This may include qualifying non-cash fair-value remeasurement
losses on financial liabilities or derivative instruments.

Do not duplicate amounts already mapped to Extraordinary
Losses - cash or another financial result metric.

If no distinct qualifying amount is disclosed, return N/A.

26. Forex Gains

Extract the net foreign exchange gain from the relevant
financial-results disclosure.

Prefer the reported net foreign exchange gains or losses
over isolated transaction examples or narrative descriptions.

If the net amount is a gain, record it as positive.

If the net amount is a loss, return N/A for Forex Gains
and map the loss to Forex Losses.

Do not duplicate the same net foreign exchange result.

27. Forex Losses

Extract the net foreign exchange loss from the relevant
financial-results disclosure.

Prefer the reported net foreign exchange gains or losses
over isolated transaction examples or narrative descriptions.

If the net amount is a loss, record it as negative.

If the net amount is a gain, return N/A for Forex Losses
and map the gain to Forex Gains.

Do not duplicate the same net foreign exchange result.

28. Dividends - Share Capital
29. Dividends - Personal Withdrawals
30. Dividends - Preferred Stock
31. Dividends - Member Capital

Extract distributions or dividend amounts only when they
are explicitly presented as qualifying Income Statement
items under the relevant template classification.

Do not extract ordinary dividends, share issuances, capital
transactions, owner distributions, or movements in equity
merely because they appear in the Statement of Changes
in Equity.

Do not infer personal withdrawals, preferred distributions,
or member capital distributions from unrelated equity
movements.

If the required distribution is not explicitly disclosed
as an eligible Income Statement item, return N/A.

32. Adjustment to Retained Earnings

Extract an adjustment only when it is explicitly presented
as a qualifying Income Statement item under the template
classification.

Do not extract retained earnings movements, opening or
closing equity balances, prior-period adjustments, or
reclassifications from the Statement of Changes in Equity
as Income Statement adjustments.

Do not use the Statement of Changes in Equity as a substitute
for an Income Statement disclosure.

If no qualifying Income Statement adjustment is explicitly
presented, return N/A.

33. Number of Employees

Extract total employee headcount at the end of the reporting
period from the relevant workforce or employee metrics
disclosure.

SOURCE SELECTION

Review the complete relevant employee metrics table before
selecting the employee count.

When multiple employee measures are presented, distinguish
between:

- Average employee headcount during the reporting period.
- Average full-time equivalent employees.
- Closing full-time equivalent employees.
- Total employee headcount at the reporting date.

Select total closing employee headcount whenever it is
explicitly disclosed.

Do not select the first employee count encountered in a
table or assume that the average headcount represents
the reporting-date workforce.

SELECTION PRIORITY

When multiple employee measures are available, apply
the following priority:

1. Total employee headcount at the reporting date.
2. Closing employee headcount explicitly identified as
   the reporting-period-end workforce.

Do not substitute:
- Average employee headcount.
- Average FTE.
- Closing FTE.
- Contingent-worker counts.
- Employee counts for a different reporting period.
- Workforce statistics for a specific department or group.

Do not treat closing FTE as equivalent to closing headcount.

SOURCE VERIFICATION

Before finalizing the metric, compare the descriptions
associated with all employee counts in the relevant table.

Verify that the selected value represents total employee
headcount at the reporting date, rather than an average
or full-time equivalent measure.

Retain the exact source description identifying the
selected headcount measure in source_fields.

If closing employee headcount is not disclosed, return N/A
unless the template explicitly permits an alternative measure.

CALCULATED SUBTOTALS

Do not extract the following metrics from the financial
statements when they are designated as calculated rows
in the template:

- GROSS INCOME
- Sustainable EBITDA
- EBITDA
- EBIT
- EBT
- NET INCOME BEFORE EXTRAORDINARIES
- NET INCOME
- DIVIDENDS AND ADJUSTMENTS

Return N/A for these rows and leave their calculation
to the calculation engine.

Do not populate a calculated subtotal by copying a
similarly named source statement total. The calculation
engine must derive it from the mapped component metrics.
"""


WORKSHEET_RULES_MAP = {
    "Income_Statement": INCOME_STATEMENT_RULES,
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
) -> str:
    """Construct the user prompt for single-metric RAG extraction."""
    valid_years = [y for y in years if y is not None]
    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object per requested year for the target variable."
        )
    else:
        year_block = "Extract the most recent fiscal period available."

    rules_block = get_worksheet_rules(worksheet)
    extracted_block = (
        f"Already extracted lines in `{worksheet}` (do NOT duplicate these amounts):\n{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_block}\n\n"
        f"{rules_block}\n\n"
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
Read Credit lens template that is saved in an excel file.
Each excel worksheet contains a table containing metric and definition as per RaboDet template guide.
This function reads these tables.
"""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx

def read_creditlens_template(state: FinancialGraphState) -> dict:
    """
    Read Credit lens template that is saved in an excel file.
    Each excel worksheet contains a table containing metric and definition as per RaboDet template guide. 
    return read_xlsx(state["excel_path"])
    """

    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:        
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, pd_df in creditlens_dfs.items():
            # pd_df = pd_df.where(pd_df.notnull(pd_df), None)

            for _, row in pd_df.iterrows():
                row_id = row["No"]
                variable = row["Variable"]
                description = row["Description"]
                formula = row["Formula"]
                remarks = row["Remarks"]
                # priority = row["Priority"]

                if variable and variable not in ["table_name", "table_description"]:
                    creditlens_metrics.append(
                        {
                            "worksheet": worksheet_name,
                            "row_id" : row_id,
                            "variable": variable,
                            "description": description if pd.notna(description) else None,
                            "formula": formula if pd.notna(formula) else None,
                            # "priority": priority if pd.notna(priority) else "Medium",
                            "remarks": remarks if pd.notna(remarks) else None
                        }
                    )
            
        return {"excel_data": creditlens_metrics, "errors": []}

    except Exception as e:
        return {"excel_data": {}, "errors": [f"Excel read error: {str(e)}"]}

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
