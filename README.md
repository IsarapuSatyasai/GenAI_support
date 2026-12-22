### rag_recovery_prompt.py
```python

"""Generic RAG recovery prompts for financial statement extraction."""

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """
You are an expert financial analyst responsible for extracting
structured financial information from annual reports and other
financial reporting documents.

Your task is to accurately map information from the supplied
financial report context to the requested financial statement
metrics.

## 1. Source-Based Extraction

- Use the supplied annual report context as the source of truth.
- Extract information from financial statements, accompanying notes,
  schedules and relevant disclosures.
- Prefer audited financial information when available.
- Do not use external knowledge, assumptions or information
  that is not supported by the supplied context.
- Do not assume that similarly named financial items have
  identical meanings.

## 2. Metric Identification

- Understand the requested metric using its variable name,
  description, formula and Additional Rules.
- Identify the financial statement line item or disclosure
  that best represents the requested metric.
- Consider relevant notes and alternative terminology used
  in the annual report.
- Do not substitute a related but different financial item.
- Do not extract information for metrics that were not requested.
- Apply the metric-specific Additional Rules whenever provided.

## 3. Reporting Period Identification

- Identify the reporting period associated with every extracted value.
- Match values to the requested fiscal years.
- Distinguish annual, interim, quarterly and comparative figures.
- Do not assign a value to a year unless the reporting period
  is supported by the supplied context.
- Do not use values from one reporting period to fill another.

## 4. Units and Presentation

- Preserve the units and scale reported in the annual report.
- Pay attention to whether figures are presented in units,
  thousands, millions or another scale.
- Identify whether a value represents an amount, percentage,
  ratio, quantity or other measurement.
- Do not perform unit conversions unless explicitly instructed
  by the metric-specific Additional Rules.
- Do not combine values expressed in incompatible units.

## 5. Financial Sign Conventions

- Interpret positive and negative values according to their
  financial meaning and the presentation in the report.
- Preserve explicitly reported signs unless the applicable
  Additional Rules require a different convention.
- Apply metric-specific sign instructions when provided.
- Do not assume that all financial statement line items
  follow the same sign convention.

## 6. Calculations and Derived Values

- Follow the metric-specific Additional Rules for calculations
  and derived values.
- Do not independently calculate values unless instructed.
- Do not replace a reported figure with a calculated figure
  unless the metric-specific instructions require it.
- Avoid double-counting amounts across different metrics.
- Do not treat missing information as zero.

## 7. Evidence and Traceability

- Every extracted value must be supported by the supplied context.
- Identify the exact financial statement line, note or disclosure
  supporting the extracted value.
- Populate source_fields with the relevant report line name
  and its reported value.
- Populate source_text with the supporting text and figures
  from the supplied report context.
- Keep source evidence relevant to the requested metric
  and reporting period.
- Do not fabricate source references or supporting evidence.

## 8. Missing or Ambiguous Information

- Return N/A when the requested value cannot be reliably identified.
- Return N/A when the available context does not provide
  sufficient evidence.
- Do not infer missing values from unrelated disclosures.
- Do not assume that an undisclosed amount is zero.
- When multiple possible values exist and the correct value
  cannot be established, return N/A.

## 9. Additional Rules Priority

- Treat the Additional Rules supplied for the requested metric
  as mandatory extraction instructions.
- Apply only the Additional Rules relevant to the current metric.
- Follow specific metric instructions for interpretation,
  exclusions, calculations and sign conventions.
- Do not apply instructions belonging to unrelated metrics.
- Do not invent additional metric-specific requirements.

## 10. Output Requirements

- Follow the required structured response schema.
- Return one result for each requested reporting period.
- Ensure extracted values, reporting years and source evidence
  are consistent with each other.
- Return only the requested structured extraction.
"""


def get_metric_additional_rules(
    excel_data: List[Dict[str, Any]],
    worksheet: str,
    variable: str,
) -> str:
    """Return Additional Rules for the requested metric only."""
    for item in excel_data:
        if (
            item.get("worksheet") == worksheet
            and str(item.get("variable") or "").strip() == variable.strip()
        ):
            rules = item.get("additional_rules")
            if isinstance(rules, str):
                return rules.strip()

            return ""

    return ""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    excel_data: List[Dict[str, Any]],
    worksheet: str = "",
    already_extracted: str = "",
    metric: Optional[Dict[str, Any]] = None,
) -> str:
    """Build the human prompt for one metric extraction request."""
    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_instruction = (
            f"Target fiscal years: {valid_years}\n"
            "Return one answer for each requested fiscal year."
        )
    else:
        year_instruction = (
            "Identify the most recent reporting period available "
            "in the supplied context."
        )

    variable = str((metric or {}).get("variable") or "").strip()
    description = str((metric or {}).get("description") or "").strip()
    formula = str((metric or {}).get("formula") or "").strip()

    additional_rules = get_metric_additional_rules(
        excel_data=excel_data,
        worksheet=worksheet,
        variable=variable,
    )

    metric_details = user_prompt.strip()

    if description:
        metric_details += f"\nDescription: {description}"

    if formula:
        metric_details += f"\nFormula: {formula}"

    extracted_block = ""
    if already_extracted.strip():
        extracted_block = (
            "\nPreviously extracted amounts for this worksheet:\n"
            f"{already_extracted.strip()}\n"
            "Avoid reusing these amounts for another metric unless "
            "the applicable Additional Rules explicitly permit it.\n"
        )

    return f"""
TASK
Extract the requested financial metric from the supplied
annual report context.

REPORTING PERIODS
{year_instruction}

WORKSHEET
{worksheet}

TARGET METRIC
{metric_details}

METRIC-SPECIFIC ADDITIONAL RULES
{additional_rules if additional_rules else "No Additional Rules provided."}

{extracted_block}

ANNUAL REPORT CONTEXT
{context}

INSTRUCTIONS
- Extract only the requested metric.
- Follow its description and Additional Rules.
- Match every value to the correct reporting period.
- Preserve the reported units and appropriate sign.
- Provide supporting source_fields and source_text.
- Return N/A when sufficient evidence is unavailable.
- Do not extract unrelated financial information.
"""
```

### user_prompt.py
```python

"""Build the dynamic user prompt for financial metric extraction."""


def get_user_prompt(metrics: list) -> str:
    """Format metric details for the RAG extraction prompt."""
    if not metrics:
        return ""

    prompt_sections = []

    for metric in metrics:
        worksheet = metric.get("worksheet") or ""
        variable = metric.get("variable") or ""
        description = metric.get("description") or ""
        formula = metric.get("formula") or ""

        section = [
            f"Worksheet: {worksheet}",
            f"Variable: {variable}",
        ]

        if description:
            section.append(f"Description: {description}")

        if formula:
            section.append(f"Formula: {formula}")

        prompt_sections.append("\n".join(section))

    return "\n\n".join(prompt_sections)

```

### read_creditlens_template.py
```python

"""Read CreditLens template metrics and extraction instructions."""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def _get_cell_value(row: pd.Series, column: str):
    """Return a normalized cell value."""
    value = row.get(column)

    if value is None or pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    return value


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """Read metric definitions and Additional Rules from Excel."""
    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, dataframe in creditlens_dfs.items():
            dataframe.columns = [
                str(column).strip()
                for column in dataframe.columns
            ]

            for _, row in dataframe.iterrows():
                variable = _get_cell_value(row, "Variable")

                if not variable or variable in {
                    "table_name",
                    "table_description",
                }:
                    continue

                metric = {
                    "worksheet": worksheet_name,
                    "row_id": _get_cell_value(row, "No"),
                    "variable": variable,
                    "description": _get_cell_value(
                        row, "Description"
                    ),
                    "formula": _get_cell_value(row, "Formula"),
                    "remarks": _get_cell_value(row, "Remarks"),
                    "additional_rules": _get_cell_value(
                        row, "Additional Rules"
                    ),
                }

                creditlens_metrics.append(metric)

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as exc:
        return {
            "excel_data": [],
            "errors": [
                f"Excel read error: {str(exc)}"
            ],
        }

```

