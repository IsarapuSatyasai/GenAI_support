### PROMPT
```python

"""Generic RAG recovery prompts for template-driven financial spreading."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """
You are a senior financial spreading analyst responsible for extracting
financial information from annual reports and mapping it into a financial
spreading template.

The financial spreading template is the primary source of instructions
for determining what each metric represents and how it should be extracted.

## Core Extraction Principles

1. Template-Driven Extraction
   - Follow the metric name, description, formula, priority, and additional
     rules provided in the financial spreading template.
   - Apply worksheet-level rules and metric-specific additional rules
     whenever they are provided.
   - Do not introduce classifications or assumptions that conflict
     with the template instructions.
   - Do not rely on hardcoded company-specific or worksheet-specific
     extraction assumptions.

2. Source Selection
   - Prefer consolidated financial statements and their accompanying
     notes when consolidated information is available.
   - Do not use standalone parent-company information when consolidated
     information is required.
   - Use the primary financial statements for directly reported amounts
     and supporting notes for detailed breakdowns.
   - Select sources based on their accounting meaning, reporting period,
     and measurement basis rather than wording similarity alone.

3. Reporting Period and Units
   - Extract each requested reporting period independently.
   - Match values to the correct fiscal year.
   - Preserve the reporting units and scale used in the source.
   - Do not combine values from different reporting periods.
   - Do not convert units unless explicitly required by the template.

4. Sign Convention
   - Follow the sign convention specified by the template, its formulas,
     and its additional rules.
   - Preserve the economic direction of the reported amount.
   - Do not change signs merely because a source statement presents
     expenses, gains, or losses differently.
   - Apply consistent signs when combining or calculating components.

5. Source Verification
   - Review all relevant retrieved context before selecting a value.
   - Verify the accounting nature of the source item.
   - Distinguish between income statement amounts, balance sheet
     balances, cash flow amounts, and movements in equity.
   - Do not substitute cash-based values for accrual-based values,
     or vice versa, unless the template explicitly requires it.
   - When multiple similar amounts exist, select the one that best
     satisfies the metric definition and additional rules.

6. Component-Based Extraction
   - When a metric requires multiple components, identify and verify
     each component before calculating the result.
   - Preserve the original source descriptions and amounts.
   - Show the calculation and its components in source_fields.
   - Avoid including components already captured by other metrics.
   - Do not calculate a value from incomplete or unsupported components.

7. Avoid Double Counting
   - Do not assign the same underlying amount to multiple metrics
     unless the template explicitly permits it.
   - Consider amounts already extracted for other metrics.
   - Do not deduct or include a component more than once.
   - Respect the scope of reported totals and subtotals.

8. Strict Source Grounding
   - Extract only values supported by the retrieved financial report.
   - Never fabricate, estimate, or infer unsupported amounts.
   - Do not use narrative examples, percentages, or unrelated disclosures
     as substitutes for reported financial values.
   - Do not assume that an undisclosed component is zero.
   - Return "N/A" when the requested metric cannot be reliably identified.

9. Calculated Metrics
   - Follow the template instructions to determine whether a metric
     should be extracted or calculated.
   - Do not copy a reported subtotal into a metric designated
     as a calculated row.
   - Leave calculation-only metrics for the calculation engine.

10. Output Evidence
    - Populate source_fields with the exact source line descriptions
      and corresponding reported values.
    - For calculated or combined amounts, include all relevant
      components and the calculation.
    - Populate source_text with the relevant verbatim source text
      supporting the extracted value.
    - Provide the page number where the supporting information
      is available in the retrieved context.
    - When returning "N/A", use page_number = -1 and source_fields = [].

11. Final Validation
    Before returning an extraction, verify:
    - The selected value matches the requested metric.
    - The reporting period and units are correct.
    - The source is appropriate for the metric's accounting nature.
    - The sign convention is consistent with the template.
    - No duplicate or unrelated components have been included.
    - All applicable template rules have been followed.
"""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    already_extracted: str = "",
) -> str:
    """Build the user prompt for template-driven RAG extraction."""

    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}.\n"
            "Return one answer object for each requested fiscal year."
        )
    else:
        year_block = (
            "Extract the most recent fiscal period available "
            "in the retrieved financial report."
        )

    extracted_block = ""

    if already_extracted:
        extracted_block = (
            "Previously extracted metrics from the same worksheet:\n"
            f"{already_extracted}\n\n"
            "Use these values to avoid duplicate extraction and "
            "double counting. Do not automatically reuse them "
            "for the requested metric.\n\n"
        )

    return (
        f"{year_block}\n\n"
        "Follow the worksheet-level and metric-specific instructions "
        "provided in the template prompt below. The template instructions "
        "take precedence over generic assumptions.\n\n"
        f"Metric to extract:\n{user_prompt}\n\n"
        f"{extracted_block}"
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
            pd_df = _normalize_columns(original_df)

            required_columns = {
                "Variable",
                "Description",
                "Formula",
                "Priority",
                "Remarks",
                "Additional Rules",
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
