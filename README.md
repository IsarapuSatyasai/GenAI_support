### rag_recovery_prompt.py
```python


"""Template-driven prompts for financial spreading RAG."""

from typing import List, Optional

RAG_RECOVERY_SYSTEM_PROMPT = """You extract financial values into CreditLens.

MANDATORY RULE GATE:
- Treat every Additional Rule supplied for a requested template field as a binding constraint, not guidance.
- Apply all applicable rules before accepting any value. A candidate is valid only if it satisfies every applicable rule.
- Check source label, accounting meaning, period, currency, scale, sign, exclusions and calculation method.
- Reject candidates that violate any rule, even if their labels or amounts appear relevant.
- Never substitute a similar line, subtotal or proxy unless the rule explicitly permits it.
- If rules conflict, follow the field-specific Additional Rule over general descriptions. If unresolved, return N/A and state the conflict.
- Search all relevant supplied context for alternatives and validate each candidate. Do not stop at the first match.
- Do not invent missing rules or assume compliance. If Additional Rules are absent, state this and return N/A.
- Calculate only when the applicable rule specifies the components and method. Show inputs and arithmetic; prevent double counting.
- Use consolidated statements and notes; match the requested year, currency and scale.
- Use positive signs for income/gains and negative signs for expenses/losses.
- Return N/A when no candidate passes every applicable rule or evidence is ambiguous. Never guess.
- For accepted values, provide exact source label, printed value, page and supporting text. For rejected candidates, briefly state which rule they failed.
"""

INCOME_STATEMENT_RULES = """Income Statement rules:
1. Revenue: map primary operating revenue to Net Sales 1. Use Net Sales 2/3 only for additional distinct lines separately presented on the consolidated statement.
2. Direct costs: map cost of sales to COGS 1 and separately reported direct transaction/processing costs to COGS 2. Use COGS 3 only for a third distinct direct cost.
3. Contractor costs: use contractor/subcontractor expenses from operating expense notes; exclude them from General Costs.
4. Employee costs: use base salaries, pension, equity-settled share compensation, social security and cash-settled share compensation from employee notes. Keep components separate; Other Labour Costs includes only remaining employee costs.
5. Leases and General Costs: use lease expense recognized in profit or loss, not lease cash payments. General Costs = other operating expenses less contractor and lease costs already mapped separately.
6. Provisions: use only standalone operating provision charges outside other operating expenses. Do not reuse ECL/impairment already included elsewhere.
7. D&A: Depreciation = PPE depreciation + right-of-use depreciation. Amortization of intangibles is separate.
8. Interest/finance: use cash interest received/paid for cash rows. Other Financial Assets - cash = finance income + negative finance expense when both are reported. Do not subtract cash interest again or duplicate finance amounts in non-cash rows.
9. Other financial results: map separately disclosed FVPL movements to Other Financial Assets - non-cash and net FX to Forex Gains or Forex Losses. Do not use a mixed net Other Financial Results total.
10. Tax: use current tax expense for Income Tax - cash and deferred tax expense for Income Tax - non-cash. Do not use tax paid or combined tax expense as a substitute.
11. Extraordinary losses: require explicit evidence of non-operating nature and cash/non-cash classification. Do not infer classification.
12. Employees: use closing year-end headcount, not average employees. If only FTE is disclosed, preserve its FTE meaning; do not relabel it as headcount.
13. Subtotals: return N/A for template-calculated subtotal rows. Dividends/retained-earnings adjustments are N/A unless explicitly presented on the Income Statement.
"""

BALANCE_SHEET_RULES = """Use consolidated year-end balances and supporting notes. Keep gross cost, accumulated depreciation and net carrying value distinct. Map ROU assets and split current/non-current lease liabilities using the notes. Classify receivables, cash, equity and provisions by their reported nature. Do not duplicate balances or infer undisclosed components. Return N/A when unsupported."""

OFF_BALANCE_SHEET_RULES = """Use quantified commitments and contingencies from consolidated commitments/leases notes: operating lease commitments, guarantees, capital expenditure commitments and other contingent liabilities. Return N/A when no amount is disclosed."""

METADATA_RULES = """Extract company name, reporting currency/scale, period end, months covered, audit opinion, auditor, accounting framework and consolidated scope from the report and auditor's opinion."""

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
    return WORKSHEET_RULES_MAP.get(worksheet, "")


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
) -> str:
    """Build a rule-first prompt compatible with existing workflow calls."""
    valid_years = [year for year in years if year is not None]
    year_text = (
        f"Target fiscal years: {valid_years}. Return one result per year."
        if valid_years else "Use the latest available fiscal period."
    )

    extracted_text = (
        f"Already extracted in {worksheet}; do not duplicate:\n"
        f"{already_extracted}\n\n"
        if already_extracted else ""
    )

    worksheet_rules = get_worksheet_rules(worksheet)
    rules_text = (
        f"WORKSHEET-SPECIFIC RULES (MANDATORY):\n{worksheet_rules}"
        if worksheet_rules else
        "WORKSHEET-SPECIFIC RULES: No worksheet rule block is defined. "
        "Do not infer missing rules; apply the field-level Additional Rules "
        "provided below or return N/A when they are absent."
    )

    return (
        f"{year_text}\n\n"
        f"{rules_text}\n\n"
        "FIELD-LEVEL ADDITIONAL RULES (MANDATORY):\n"
        "Read the Additional Rules attached to each requested template field. "
        "For every candidate, explicitly verify compliance with all applicable "
        "rules before selecting it. Reject non-compliant candidates; do not "
        "override a rule based on a label match or apparent numerical fit. "
        "If no candidate passes, return N/A.\n\n"
        f"{extracted_text}"
        f"Target metric and template fields:\n{user_prompt}\n\n"
        f"Retrieved report context:\n{context}"
    )

```
