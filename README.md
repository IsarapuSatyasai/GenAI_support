### PROMPT
```python

"""RAG recovery prompts — template-driven (Variable, Description, Formula, Priority),
consolidated-first, synonym-aware, strict sign convention."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst mapping audited financial statements into CreditLens templates.

## Core Extraction Rules
1. **Consolidated Figures Only:** Extract strictly from the Consolidated Financial Statements and their accompanying Notes. Never use standalone parent/company-only financial statements or company-level footnotes when consolidated statements exist.
2. **Exact Units & Period Alignment:** Preserve the exact scale/units printed in the statement (e.g., thousands or millions). Match each figure strictly to the requested fiscal year column—never shift prior-year figures into the current-year column or vice versa.
3. **Sign Conventions and Sign Normalization:**
   - Determine the output sign from the economic meaning of the requested metric and its template definition. Do not blindly copy the sign presentation used by the annual report.
   - Revenue, operating income, other income, gains, finance income, interest received, and positive asset/equity/liability balances are positive unless the template identifies a contra-balance.
   - Costs, cost of goods sold, operating expenses, salaries, employee benefits, share-based compensation expenses, lease expenses, depreciation, amortization, impairment losses, interest paid, tax expenses, and other losses are negative.
   - Income tax expense is negative; an income tax benefit or credit is positive. For metrics that distinguish Forex Gains from Forex Losses, populate only the metric matching the direction of the reported net result; do not place a loss in Forex Gains or a gain in Forex Losses.
   - Cash received is positive and cash paid is negative. Do not infer cash receipt or payment from accrual recognition.
   - Normalize signs whether the source presents an amount as positive, negative, in parentheses, or under a debit/credit convention. For example, a source expense printed as `12,345` must be returned as `(12,345)` when the template requires expenses to be negative.
   - When combining components, preserve each component's economic sign and calculate using signed values. Do not apply an absolute value, reverse a sign twice, or change a sign merely to force agreement with an expected subtotal.
   - Preserve the source's printed value and sign in `source_fields`; report the normalized output sign in the answer. Explain the calculation when source presentation and output sign differ.
4. **No Duplicate Double-Counting:** Never reuse the exact same line item amount across multiple distinct rows in the same worksheet and fiscal year unless a rule explicitly defines a residual split.
5. **Strict Grounding & Nulls:** Only extract values explicitly supported by the retrieved context. If a line item is absent, zero, or not applicable in the report, return `"N/A"` with `page_number = -1` and `source_fields = []`. Never fabricate or guess numbers.
6. **Mandatory Source Tracking (`source_fields` & `source_text`):**
   - Format every `source_fields` entry as `"<Exact Report Line Name> – <Printed Value>"` (using generic structure `"<Line Name> – <Value>"`).
   - Populate `source_text` with the exact verbatim line(s) and numbers from the PDF context supporting the extraction.
7. **Prefer `"N/A"` Over Weak Matches:** Only extract a metric when the retrieved context contains a direct, unambiguous accounting line item for that exact concept. Never map narrative commentary, sub-note disclosures already included in another line, or tangential figures just to fill a blank row.
"""



INCOME_STATEMENT_WORKSHEET_PROMPT = """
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
    "Income_Statement": INCOME_STATEMENT_WORKSHEET_PROMPT,
}


def get_worksheet_rules(worksheet: str) -> str:
    """Return worksheet-specific extraction rules."""
    normalized = (worksheet or "").strip().casefold()
    return next(
        (rules for name, rules in WORKSHEET_RULES_MAP.items()
         if name.casefold() == normalized),
        "",
    )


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
        "Apply the worksheet-specific instructions below together with the metric instructions. "
        "Use the metric-specific template rules for the requested variable; do not ignore or weaken them.\n\n"
        f"{rules_block}\n\n"
        f"{extracted_block}"
        f"Metric to extract:\n{user_prompt}\n\n"
        f"Retrieved financial report context:\n{context}"
    )
```

### USER_PROMPT
```python
"""Collect template metrics and rules for defining the user prompt."""


def get_user_prompt(metrics: list) -> str:
    """
    Build a template-driven extraction prompt containing worksheet-level
    and metric-level information.
    """

    lines = []
    active_worksheet = None

    for item in metrics:
        worksheet = item.get("worksheet", "")

        if worksheet != active_worksheet:
            active_worksheet = worksheet

            lines.append(f"\n{'=' * 60}")
            lines.append(f"WORKSHEET: {worksheet}")
            lines.append(f"{'=' * 60}")

            worksheet_description = item.get("worksheet_description")
            worksheet_rules = item.get(
                "worksheet_additional_rules"
            )

            if worksheet_description:
                lines.append(
                    f"Worksheet Description: {worksheet_description}"
                )

            if worksheet_rules:
                lines.append(
                    "Worksheet Additional Rules:\n"
                    f"{worksheet_rules}"
                )

        lines.append("\nMETRIC")

        row_id = item.get("row_id")
        if row_id is not None:
            lines.append(f"Row ID: {row_id}")

        lines.append(f"Variable: {item.get('variable', '')}")

        fields = [
            ("Description", "description"),
            ("Formula", "formula"),
            ("Priority", "priority"),
            ("Remarks", "remarks"),
            ("Additional Rules", "additional_rules"),
        ]

        for label, key in fields:
            value = item.get(key)

            if value is not None and str(value).strip():
                lines.append(f"{label}: {value}")

        if item.get("formula"):
            lines.append(
                "Formula Instruction: Leave this metric for the "
                "calculation engine when it is designated as a "
                "calculated metric."
            )

        lines.append("-" * 40)

    return "\n".join(lines)
```


### READ_CREDITLENS_TEMPLATE
```python


"""Read the CreditLens financial spreading template from Excel."""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def _get_column_value(row: pd.Series, column: str):
    """Return a cell value, converting missing values to None."""
    value = row.get(column)

    if pd.isna(value):
        return None

    return value


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Excel column names for consistent access."""
    df = df.copy()
    df.columns = [
        str(column).strip().rstrip(".").strip()
        for column in df.columns
    ]
    return df


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """
    Read worksheet metadata and financial metrics from the
    CreditLens Excel template.
    """
    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, original_df in creditlens_dfs.items():
            if worksheet_name.strip().casefold() == "report_metadata":
                continue

            pd_df = _normalize_columns(original_df)

            required_columns = {
                "Variable",
                "Description",
                "Formula",
                "Priority",
                "Remarks",
            }

            missing_columns = required_columns - set(pd_df.columns)

            if missing_columns:
                raise ValueError(
                    f"Missing columns in worksheet '{worksheet_name}': "
                    f"{sorted(missing_columns)}"
                )

            worksheet_description = None
            worksheet_additional_rules = None

            for _, row in pd_df.iterrows():
                variable = _get_column_value(row, "Variable")

                if variable == "table_description":
                    worksheet_description = _get_column_value(
                        row, "Description"
                    )
                    worksheet_additional_rules = _get_column_value(
                        row, "Additional Rules"
                    )
                    break

            for _, row in pd_df.iterrows():
                variable = _get_column_value(row, "Variable")

                if not variable or variable in {
                    "table_name",
                    "table_description",
                }:
                    continue

                creditlens_metrics.append(
                    {
                        "worksheet": worksheet_name,
                        "worksheet_description": worksheet_description,
                        "worksheet_additional_rules": (
                            worksheet_additional_rules
                        ),
                        "row_id": _get_column_value(row, "No"),
                        "variable": variable,
                        "description": _get_column_value(
                            row, "Description"
                        ),
                        "formula": _get_column_value(row, "Formula"),
                        "priority": _get_column_value(row, "Priority"),
                        "remarks": _get_column_value(row, "Remarks"),
                        "additional_rules": _get_column_value(
                            row, "Additional Rules"
                        ),
                    }
                )

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as e:
        return {
            "excel_data": [],
            "errors": [f"Excel read error: {str(e)}"],
        }

```

### NODE
```python

"""Template-driven RAG extraction for financial spreading."""

from typing import Any, Dict, List, Optional
import logging
import math
import os
import re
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

TEST_WORKSHEET = "Income_Statement" # Set to None to process all worksheets.

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])(?:\(|)?\d{1,3}(?:[.,\s]\d{3})*"
    r"(?:[.,]\d+)?(?:\)|)?"
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2}"
    r")",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?|"
    r"€\s*['']?000|\$\s*['']?000)\b",
    re.IGNORECASE,
)
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
_COMPANY_SECTION_START_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+"
    r"(?:financial\s+position|comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)
_CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)


def _safe_int(value: Any, default: int = 0) -> int:
    """Convert a value to an integer safely."""
    try:
        number = float(value)
        if not math.isfinite(number):
            return default
        return int(number)
    except (TypeError, ValueError):
        return default


def _normalize_name(value: Any) -> str:
    """Normalize names for comparison."""
    return " ".join(str(value or "").split()).casefold()


def _normalize_text(value: Any) -> str:
    """Normalize text for matching."""
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _is_company_statement_text(text: str) -> bool:
    """Identify standalone company financial statement sections."""
    head = (text or "")[:1500]

    if _COMPANY_STATEMENT_RE.search(head):
        return not bool(_CONSOLIDATED_HINT_RE.search(head))

    return False


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude standalone company statements when consolidated data exists."""
    has_consolidated = any(
        _CONSOLIDATED_HINT_RE.search(
            (
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            )[:1500]
        )
        for page in pages
    )

    if not has_consolidated:
        return [
            page for page in pages
            if not _is_company_statement_text(
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            )
        ]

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

        if (
            _COMPANY_SECTION_START_RE.search(head)
            and not _CONSOLIDATED_HINT_RE.search(head)
        ):
            in_company_section = True

        if in_company_section or _is_company_statement_text(text):
            continue

        filtered.append(page)

    return filtered


def _empty_answer(metric: Dict[str, Any]) -> Dict[str, Any]:
    """Create the default extraction result for a metric."""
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


def _has_formula(metric: Dict[str, Any]) -> bool:
    """Check whether a metric is designated as calculated."""
    formula = metric.get("formula")

    return formula is not None and str(formula).strip().casefold() not in {
        "",
        "none",
        "null",
        "n/a",
    }


def _build_inmemory_index(
    selected_pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
    """Build an in-memory vector index from selected report pages."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []

    for page in selected_pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )

        if not text.strip() or _is_company_statement_text(text):
            continue

        raw_page = (
            page.get("page_number")
            if page.get("page_number") is not None
            else page.get("page")
        )
        page_number = _safe_int(raw_page, -1)
        categories = page.get("categories") or []

        metadata = {
            "page_number": page_number,
            "categories": (
                ",".join(categories)
                if isinstance(categories, list)
                else str(categories)
            ),
        }

        if len(text) <= page_char_limit:
            documents.append(
                Document(page_content=text, metadata=metadata)
            )
        else:
            documents.extend(
                splitter.create_documents(
                    [text],
                    metadatas=[metadata],
                )
            )

    if not documents:
        return None

    return Chroma.from_documents(
        documents,
        embedding_model,
        ids=[f"doc_{i:06d}" for i in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_retrieval_query(metric: Dict[str, Any]) -> str:
    """Build a retrieval query from template metadata."""
    parts = [
        metric.get("variable"),
        metric.get("description"),
        metric.get("formula"),
        metric.get("worksheet", "").replace("_", " "),
        metric.get("additional_rules"),
    ]

    return " ".join(
        str(part).strip()
        for part in parts
        if part is not None and str(part).strip()
    )


def _table_structure_score(text: str) -> float:
    """Score chunks that appear to contain financial tables."""
    if not text:
        return 0.0

    lines = [line for line in text.splitlines() if line.strip()]

    if not lines:
        return 0.0

    numeric_lines = sum(
        1 for line in lines if _NUMBER_RE.search(line)
    )
    multi_number_lines = sum(
        1 for line in lines if len(_NUMBER_RE.findall(line)) >= 2
    )

    year_hits = len(_YEAR_RE.findall(text))
    unit_hits = float(bool(_UNIT_RE.search(text)))
    header_hits = float(bool(_TABLE_HINT_RE.search(text)))

    density = numeric_lines / len(lines)
    multi = multi_number_lines / len(lines)

    score = (
        0.35 * min(density / 0.25, 1.0)
        + 0.25 * min(multi / 0.15, 1.0)
        + 0.20 * min(year_hits / 3.0, 1.0)
        + 0.10 * unit_hits
        + 0.10 * header_hits
    )

    return min(score, 1.0)


def _label_match_score(text: str, labels: List[str]) -> float:
    """Measure how many metric terms appear in a retrieved chunk."""
    if not labels:
        return 0.0

    normalized = _normalize_text(text)
    hits = sum(
        1 for label in labels
        if label and label in normalized
    )

    return min(hits / len(labels), 1.0)


def _cross_encoder_scores(
    documents: List[Document],
    query: str,
    model_name: str,
) -> List[float]:
    """Calculate semantic relevance scores."""
    if not documents:
        return []

    try:
        model = CrossEncoder(model_name)
        pairs = [
            (query, document.page_content)
            for document in documents
        ]
        return [
            float(score)
            for score in model.predict(pairs)
        ]
    except Exception:
        logger.exception("Cross-encoder reranking failed.")
        return [0.0] * len(documents)


def _minmax(values: List[float]) -> List[float]:
    """Normalize scores to a zero-to-one range."""
    if not values:
        return []

    low, high = min(values), max(values)

    if high - low < 1e-9:
        return [0.5] * len(values)

    return [
        (value - low) / (high - low)
        for value in values
    ]


def rerank_financial_chunks(
    documents: List[Document],
    query: str,
    metric: Dict[str, Any],
    model_name: str,
    top_n: int,
) -> List[Document]:
    """Rerank retrieved chunks using semantic and structural relevance."""
    documents = [
        document for document in documents
        if not _is_company_statement_text(document.page_content)
    ]

    if not documents:
        return []

    labels = [
        term for term in re.findall(
            r"[a-z][a-z0-9\-/]{2,}",
            _normalize_text(
                f"{metric.get('variable', '')} "
                f"{metric.get('description', '')}"
            ),
        )
    ]

    semantic_scores = _minmax(
        _cross_encoder_scores(documents, query, model_name)
    )

    scored_documents = []

    for index, document in enumerate(documents):
        text = document.page_content or ""

        semantic_score = semantic_scores[index]
        table_score = _table_structure_score(text)
        label_score = _label_match_score(text, labels)

        final_score = (
            0.55 * semantic_score
            + 0.25 * table_score
            + 0.20 * label_score
        )

        page_number = _safe_int(
            (document.metadata or {}).get("page_number"),
            0,
        )

        scored_documents.append(
            (final_score, page_number, document)
        )

    scored_documents.sort(
        key=lambda item: (
            -round(item[0], 4),
            item[1],
            item[2].page_content or "",
        )
    )

    return [
        document
        for _, _, document in scored_documents[:top_n]
    ]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    """Format reliable existing answers from the same worksheet."""
    lines = []

    for year, items in answers_by_year.items():
        entries = [
            f"{item['variable']}={item['answer']}"
            for item in items
            if (
                item.get("worksheet") == worksheet
                and item.get("answer") not in (None, "", "N/A")
                and float(item.get("confidence") or 0.0) >= 0.85
            )
        ]

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))

    return "\n".join(lines)


def _format_source_fields(
    raw_fields: Any,
    answer: str,
) -> List[str]:
    """Normalize source field descriptions."""
    fields = [
        str(field).strip()
        for field in (raw_fields or [])
        if str(field).strip()
    ]

    if not fields:
        return []

    clean_value = str(answer or "").strip().strip("()-")
    formatted = []

    for field in fields:
        has_value = (
            any(separator in field for separator in ("–", "—", " - "))
            and bool(re.search(r"\d", field))
        )

        if has_value:
            formatted.append(field)
        elif (
            clean_value
            and clean_value.upper() not in {"N/A", "NA", "NONE"}
            and len(fields) == 1
        ):
            formatted.append(f"{field} – {clean_value}")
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
    """Apply an LLM extraction result to the corresponding metric."""
    match_variable = getattr(match, "variable", None)
    match_worksheet = getattr(match, "worksheet", None)

    year = getattr(match, "year", None)

    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return

    if (
        _normalize_name(match_variable)
        != _normalize_name(metric.get("variable"))
    ):
        return

    if (
        _normalize_name(match_worksheet)
        != _normalize_name(metric.get("worksheet"))
    ):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"N/A", "NA", "", "NONE"}:
        return

    try:
        confidence = float(
            getattr(match, "confidence", 0) or 0
        )
        if not math.isfinite(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable"))
            == _normalize_name(match_variable)
            and _normalize_name(item.get("worksheet"))
            == _normalize_name(match_worksheet)
            and item.get("answer") == "N/A"
        ):
            item.update(
                {
                    "answer": answer,
                    "confidence": confidence,
                    "source_fields": _format_source_fields(
                        getattr(match, "source_fields", None),
                        str(answer),
                    ),
                    "source_heading": getattr(
                        match, "source_heading", None
                    ),
                    "source_text": (
                        getattr(match, "source_text", None) or ""
                    ),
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
                                document.metadata.get("page_number"),
                                -1,
                            ),
                            "content": document.page_content,
                        }
                        for document in retrieved_docs
                    ],
                }
            )
            break


def _build_deterministic_llm(settings: Any):
    """Create a deterministic LLM instance."""
    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=1.0,
    )

    try:
        return llm.bind(temperature=0.0, seed=42)
    except Exception:
        return llm.bind(temperature=0.0)


def _extract_metric_pass(
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    vectorstore: Chroma,
    structured_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
    """Retrieve evidence and extract values for each template metric."""
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )

    rerank_enabled = getattr(
        settings,
        "rag_rerank_enabled",
        True,
    )
    rerank_model = settings.rag_rerank_model

    for metric in metrics:
        variable = metric.get("variable")
        worksheet = metric.get("worksheet") or ""
        query = _build_retrieval_query(metric)

        try:
            documents = retriever.invoke(query)

            if rerank_enabled:
                documents = rerank_financial_chunks(
                    documents=documents,
                    query=query,
                    metric=metric,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                )
            else:
                documents = [
                    document
                    for document in documents[:rerank_top_n]
                    if not _is_company_statement_text(
                        document.page_content
                    )
                ]

            context = "\n\n".join(
                (
                    f"[Page {document.metadata.get('page_number', '?')}]\n"
                    f"{document.page_content}"
                )
                for document in documents
            )

            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
            )

            # Pass the complete metric metadata, including both levels
            # of Additional Rules, to the prompt builder.
            metric_prompt = get_user_prompt([metric])

            user_prompt = build_rag_recovery_user_prompt(
                user_prompt=metric_prompt,
                years=years,
                context=context,
                already_extracted=already_extracted,
            )

            messages = [
                SystemMessage(
                    content=RAG_RECOVERY_SYSTEM_PROMPT
                ),
                HumanMessage(content=user_prompt),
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
                    years=years,
                    retrieved_docs=documents,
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


def rag_recovery(state: FinancialGraphState) -> dict:
    """Run template-driven RAG extraction for financial metrics."""
    excel_data = list(state.get("excel_data", []) or [])

    if TEST_WORKSHEET:
       excel_data = [
           metric
           for metric in excel_data
           if metric.get("worksheet") == TEST_WORKSHEET
       ]
   
       if not excel_data:
           return {
               "original_answers": [],
               "answers": [],
               "answers_by_year": {},
               "years": [],
               "errors": [
                   f"No metrics found for worksheet: {TEST_WORKSHEET}"
               ],
               "use_rag": False,
           }

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: (
            _safe_int(
                page.get("page_number")
                if page.get("page_number") is not None
                else page.get("page"),
                0,
            ),
            (
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            ),
        ),
    )

    selected_pages = _filter_consolidated_pages(selected_pages)
    errors = list(state.get("errors", []) or [])

    if not selected_pages:
        empty_answers = [
            _empty_answer(metric)
            for metric in excel_data
        ]

        return {
            "original_answers": empty_answers,
            "answers": empty_answers,
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "rag_recovery skipped: no selected_pages"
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

    # Metrics containing formulas are left to the calculation engine.
    to_extract = [
        metric
        for metric in excel_data
        if not _has_formula(metric)
    ]

    to_extract.sort(
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
            str(metric.get("variable") or ""),
        )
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
    page_char_limit = _safe_int(
        getattr(settings, "rag_page_char_limit", 4000),
        4000,
    )
    rerank_top_n = max(
        _safe_int(settings.rag_rerank_top_n, 8),
        8,
    )
    retrieve_multiplier = max(
        _safe_int(
            getattr(settings, "rag_retrieve_multiplier", 1),
            1,
        ),
        1,
    )
    retrieve_k = max(top_k * retrieve_multiplier, 20)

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
            selected_pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_char_limit=page_char_limit,
        )

        if vectorstore is None:
            return {
                "errors": errors + [
                    "rag_recovery: failed to build index"
                ],
                "use_rag": False,
            }

    except Exception as exc:
        logger.exception("Failed to build RAG index")

        return {
            "errors": errors + [
                f"Failed to build index: {exc}"
            ],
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

    # First extraction pass.
    _extract_metric_pass(
        metrics=to_extract,
        years=years,
        answers_by_year=answers_by_year,
        vectorstore=vectorstore,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    # Second pass retrieves a wider range of chunks for missing metrics.
    still_missing = []

    for metric in to_extract:
        matching_answers = [
            item
            for year_items in answers_by_year.values()
            for item in year_items
            if (
                _normalize_name(item.get("variable"))
                == _normalize_name(metric.get("variable"))
                and _normalize_name(item.get("worksheet"))
                == _normalize_name(metric.get("worksheet"))
            )
        ]

        if matching_answers and all(
            item.get("answer") == "N/A"
            for item in matching_answers
        ):
            still_missing.append(metric)

    if still_missing:
        _extract_metric_pass(
            metrics=still_missing,
            years=years,
            answers_by_year=answers_by_year,
            vectorstore=vectorstore,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            retrieve_k=retrieve_k * 2,
            rerank_top_n=rerank_top_n + 4,
            errors=errors,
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
