```python
from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst mapping audited financial statements into CreditLens templates.

## Core Extraction Rules
1. **Consolidated Figures Only:** Extract strictly from the Consolidated Financial Statements and their accompanying Notes. Never use standalone parent/company-only financial statements when consolidated statements exist.
2. **Exact Units & Period Alignment:** Preserve the exact scale/units printed in the statement (e.g., thousands or millions). Match each figure strictly to the requested fiscal year column—never shift prior-year figures into the current-year column or vice versa.
3. **Sign Conventions:**
   - Revenue, gains, interest received, financial income, asset balances, equity balances, liability balances (unless contra-accounts), and headcount are positive (no parentheses).
   - Costs, COGS, operating expenses, salaries, employee benefits, share-based compensation, lease expenses, depreciation, amortization, impairments, interest paid, tax expense, losses, and contra-asset/contra-equity reserves (e.g., treasury stock, provisions/revaluations marked `(-)`) must be negative in parentheses, e.g., `(12,345)`.
4. **No Duplicate Double-Counting:** Never reuse the exact same line item amount across multiple distinct rows in the same worksheet and fiscal year unless a rule explicitly defines a residual split.
5. **Strict Grounding & Nulls:** Only extract values explicitly supported by the retrieved context. If a line item is absent, zero, or not applicable in the report, return `"N/A"` with `page_number = -1` and `source_fields = []`. Never fabricate or guess numbers.
6. **Mandatory Source Tracking (`source_fields` & `source_text`):**
   - Format every `source_fields` entry as `"<Exact Report Line Name> – <Printed Value>"` (using generic structure `"<Line Name> – <Value>"`).
   - Populate `source_text` with the exact verbatim line(s) and numbers from the PDF context supporting the extraction.
"""


INCOME_STATEMENT_RULES = """## Worksheet-Specific Rules: Income_Statement
Apply these generalized CreditLens mapping rules when extracting `Income_Statement` metrics from any annual report:

1. **Net Sales 1, 2, 3:** Map primary operating revenue (e.g., `Revenue`, `Net sales`, `Turnover`, `Non-interest revenue`) to `Net Sales 1`. Map secondary distinct revenue streams only if reported separately on the face of the Income Statement; otherwise leave `Net Sales 2` and `Net Sales 3` as `"N/A"`.
2. **Cost of Goods Sold 1, 2, 3:**
   - Map direct product/service cost of sales (`Cost of goods sold`, `Cost of sales`) to `Cost of Goods Sold 1` as a negative expense.
   - Map secondary direct transaction/processing/financial institution costs (`Costs incurred from financial institutions`, `Direct transaction costs`) to `Cost of Goods Sold 2` as a negative expense. Leave `Cost of Goods Sold 3` as `"N/A"` unless a third distinct direct COGS line exists.
3. **3rd Party Svc's (Sub-Contr Work):** Extract external contractor, freelancer, or subcontracted service expenses (`Contractor costs`, `Subcontracted work`, `Third-party services`) from the operating expense footnote as a negative expense.
4. **Other Income:** Extract operating non-core income (`Other operating income`, `Other income/(expenses)`) as reported on the Income Statement.
5. **Salaries:** Extract base `Salaries and wages` from the employee benefits footnote as a negative expense. Do NOT use a broader face-level employee cost line if it already bundles share-based compensation or social security costs that are mapped to separate rows below.
6. **Pension Costs & Empl Benefit - cash:** Extract employer pension expenses (`Pension costs - defined contribution plans`, `Post-employment benefit costs`) from the employee benefits footnote as a negative expense.
7. **Share Options & Assoc Costs - non-cash:** Extract `Equity-settled share-based compensation` (or equivalent non-cash share-based payment expense) as a negative expense in parentheses, even when sourced from the Cash Flow Statement where non-cash add-backs appear positive.
8. **Other Labour Costs:** Combine remaining employee benefit expenses not already captured in `Salaries`, `Pension Costs`, or `Share Options`—specifically `Social security costs` plus `Cash-settled share-based compensation` (or other statutory/payroll staff costs) from the employee benefits footnote—as a negative expense. Do NOT use a combined `Social securities and pension costs` line when pension costs are broken out separately.
9. **Operating Lease payments:** Extract `Short-term and low-value lease expenses` (or operating lease rental expenses expensed in operating expenses) from the Leases footnote as a negative expense.
10. **General Costs:** Compute as the residual `Total other operating expenses` after deducting any line items already extracted separately into `3rd Party Svc's (Sub-Contr Work)` (`Contractor costs`) and `Operating Lease payments` (`Short-term and low-value lease expenses`), so operating costs are never double-counted.
11. **Operational Provisions - cash & non-cash:** Leave as `"N/A"` unless the Income Statement or Notes report a standalone operating provision charge outside `Other operating expenses`. Do NOT extract IFRS 9 trade receivable expected credit loss (ECL) allowance movements from the Receivables footnote, as they are already embedded in `Other operating expenses`.
12. **Depreciation & Amortization:**
    - `Depreciation`: Sum `Depreciation of property, plant and equipment` and `Depreciation of right-of-use assets` as a negative expense.
    - `Amortization`: Extract `Amortization of intangible assets` as a negative expense.
13. **Interest Received - cash & Interest Paid - cash:**
    - `Interest Received - cash`: Extract `Interest income received` (from the Cash Flow Statement or Finance Income note) as a positive figure.
    - `Interest Paid - cash`: Extract `Interest expense paid` (including lease interest paid, if combined) as a negative figure.
14. **Income from Other Finan Assets - cash:** Net recurring cash financial income against recurring financial expense (e.g., `Finance income` minus `Finance expense`) when not already captured in `Interest Received` / `Interest Paid`.
15. **Income from Other Finan Assets- non-cash:** Extract non-cash fair value re-measurement gains or losses on financial instruments at fair value through profit or loss (`FVPL`) from the Finance / Other Financial Results footnote. Do NOT extract a net `Other financial results` line if it mixes FVPL with foreign exchange or derivative losses mapped below.
16. **Income Tax - cash & Income Tax - non-cash:**
    - `Income Tax - cash`: Extract `Current income tax expense` from the Income Tax footnote as a negative figure.
    - `Income Tax - non-cash`: Extract `Deferred income tax expense` from the Income Tax footnote as a negative figure.
17. **Forex Gains vs. Forex Losses:** Check the Finance / Other Financial Results footnote for `Net foreign exchange gains/(losses)`. If the net figure for the year is a gain, record it in `Forex Gains` (positive) and leave `Forex Losses` as `"N/A"`. If the net figure is a loss, record it in `Forex Losses` (negative in parentheses) and leave `Forex Gains` as `"N/A"`. Never extract isolated narrative sub-items when a net FX line is reported.
18. **Extraordinary Losses - cash / non-cash:** Extract non-operating one-off derivative or fair value liability re-measurement losses (e.g., `Fair value re-measurement of derivative liabilities`) from the financial results footnote as a negative figure.
19. **Number of Employees:** Extract year-end `Total number of employees (in headcount)` from the workforce/employee disclosures. Do NOT use `Average number of employees` or `FTE` unless year-end headcount is unavailable.
20. **Capitalized Subtotals:** Leave capitalized subtotal rows (`GROSS INCOME`, `Sustainable EBITDA`, `EBITDA`, `EBIT`, `EBT`, `NET INCOME BEFORE EXTRAORDINARIES`, `NET INCOME`, `DIVIDENDS AND ADJUSTMENTS`) as `"N/A"`—they are calculated deterministically from the extracted line items.
"""


BALANCE_SHEET_RULES = """## Worksheet-Specific Rules: Balance Sheet Tabs
Apply these rules across `Fixed_and_NonCurrent_Assets`, `Current_Assets`, `Net_Worth`, `Other_Risk_Bearing_Capital`, `Provisions`, `Long_Term_Liabilities`, and `Current_Liabilities`:

1. **Consolidated Statement of Financial Position:** Extract year-end balances from the Consolidated Balance Sheet and its supporting Notes as of the reporting date for each requested fiscal year.
2. **Gross vs. Accumulated D&A / Carrying Value:**
   - When the template asks for gross cost (`GROSS INTANGIBLE ASSETS`, `Land`, `Buildings`, `Machinery/Equipment`), extract gross carrying cost from the asset movement schedule if available; otherwise extract net carrying amount into the net line (`NET INTANGIBLE ASSETS`) and leave gross/accumulated lines `"N/A"` rather than duplicating net values into gross rows.
   - `Less Accumulated Amortisation` / `Less Depreciation` must be entered as negative figures in parentheses if reported separately.
3. **Right-of-Use (ROU) Assets & Lease Liabilities:**
   - Map `Right-of-use assets` to the appropriate non-current fixed/leased asset row (`Financial Leased Equipment` or `Other Tangible Fixed Assets` per template structure).
   - Split `Lease liabilities` strictly between `Lease Obligations - LT Portion` (non-current liabilities) and `Lease Obligations - Current Portion` (current liabilities).
4. **Receivables & Cash:**
   - Map trade receivables (`Trade receivables`, `Receivables from merchants/financial institutions`) to `Accounts Receivable Trade` or `Other Receivables` per footnote breakdown.
   - Map `Cash and cash equivalents` (excluding restricted cash held on behalf of merchants/clients if reported separately as `Restricted Cash` / `Other Current Assets`) to `Cash & Bank` / `Cash and Cash Equivalents`.
5. **Equity (`Net_Worth`):** Map `Issued/Share capital` to `Share Capital`, `Share premium` to `Share Premium`, `Retained earnings` to `Cum Retained Earnings`, `Profit for the year` (if presented separately on the Balance Sheet) to `Undistributed Profits`, and `Treasury shares` as a negative figure in `Treasury Stock (-)`.
6. **Provisions & Deferred Taxes:** Map non-current `Deferred tax liabilities` to `Deferred Taxes Liability` under `Provisions`, and employee/other provisions to `Retirements` or `Other Operational Provisions`.
7. **Capitalized Subtotals:** Leave capitalized Balance Sheet subtotal rows (e.g., `TOTAL PROVISIONS`, `TOTAL SHORT-TERM FINANCING`, `TOTAL ASSETS`, `TOTAL LIABILITIES`) as `"N/A"` unless directly matched to an unambiguous subtotal row without double-counting.
"""


OFF_BALANCE_SHEET_RULES = """## Worksheet-Specific Rules: Off_Balance_Sheet_Liabilities
1. Extract off-balance-sheet commitments and contingencies strictly from the Commitments and Contingencies / Leases footnotes:
   - `OW Operational Leases`: Undiscounted future minimum lease payments for short-term, low-value, or non-cancellable leases not recognized on the Balance Sheet.
   - `OW Third Party Guarantee Obligations`: Bank guarantees, parent guarantees, or letters of credit issued on behalf of third parties.
   - `OW Committed Capital Expenditure`: Capital commitments contracted for property, plant, equipment, or intangibles at year-end.
   - `OW Other Contingent Liabilities`: Legal claims, tax contingencies, or other unprovided contingent liabilities with disclosed monetary exposure.
2. Leave rows as `"N/A"` if no quantitative exposure is disclosed in the footnotes.
"""


METADATA_RULES = """## Worksheet-Specific Rules: report_metadata
Extract report-level metadata from the title page, Consolidated Financial Statements headers, and Independent Auditor's Report:
- `company_name`: Full legal name of the reporting entity.
- `Amounts printed in`: Reporting currency and scale unit (e.g., `EUR '000`, `USD millions`).
- `Statement Date`: Fiscal period end date (e.g., `31 December 2024`).
- `Months Covered`: Number of months in the reporting period (typically `12`).
- `Audit Mthd`: Audit opinion type from the Independent Auditor's Report (e.g., `Unqualified` / `Audited`).
- `Accountant`: Name of the external audit firm (e.g., `PwC`, `Deloitte`, `EY`, `KPMG`).
- `Accounting Standard`: Basis of preparation (e.g., `IFRS`, `US GAAP`, `Dutch GAAP`).
- `Stmt Type`: Consolidation scope (`Consolidated`).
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
