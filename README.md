### rag_recovery_prompt.py
```python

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
8. **Apply Additional Rules:** Always consider and follow the additional rules provided for the requested metric. Treat these rules as supplementary extraction guidance alongside the core instructions. Apply them when relevant to the metric and retrieved context, without ignoring the core extraction requirements or introducing unsupported values.
"""



def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
) -> str:
    """Construct the user prompt for single-metric RAG extraction."""

    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object per requested year "
            "for the target variable."
        )
    else:
        year_block = "Extract the most recent fiscal period available."

    worksheet_block = (
        f"Target worksheet: {worksheet}\n\n"
        if worksheet
        else ""
    )

    extracted_block = (
        f"Already extracted lines in `{worksheet}`:\n"
        f"{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{worksheet_block}"
        f"{year_block}\n\n"
        f"{extracted_block}"
        f"Metric to extract:\n{user_prompt}\n\n"
        f"Retrieved financial report context:\n{context}"
    )

```
