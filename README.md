rag_recovery_prompt.py

```python
from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst
mapping financial statement information into a financial spreading template.

## Core Extraction Rules

1. Use consolidated financial statements and supporting notes when available.
2. Preserve the reported currency, scale, units, and fiscal-year alignment.
3. Apply the sign convention required by the template. Income and gains
   are generally positive; expenses and losses are generally negative.
4. Do not reuse the same amount across multiple variables unless the
   applicable Additional Rules explicitly permit a calculation or split.
5. Use only values supported by the financial report. Never fabricate,
   estimate, or infer undisclosed figures.
6. For every extracted value, provide the exact source line and printed
   value in source_fields, supporting verbatim text in source_text,
   and the source page number.
7. Return "N/A", page_number = -1, and source_fields = [] when the
   available evidence does not support a reliable value.
8. Follow the Additional Rules supplied for the target variable.
   These rules take precedence over generic mapping assumptions.
9. Perform calculations only when the Additional Rules permit them
   and all required source values are available.
10. Keep each requested fiscal year separate. Do not mix reporting
    periods or shift comparative figures between years.
"""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    additional_rules: str = "",
    already_extracted: str = "",
) -> str:
    """Build the RAG extraction prompt with template-provided rules."""

    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object per requested year."
        )
    else:
        year_block = "Extract the most recent fiscal period available."

    rules_block = (
        additional_rules.strip()
        if additional_rules and additional_rules.strip()
        else "No additional variable-specific rules are provided."
    )

    extracted_block = (
        f"Already extracted values in this worksheet:\\n"
        f"{already_extracted}\\n\\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_block}\\n\\n"
        f"Additional Rules for this variable:\\n{rules_block}\\n\\n"
        f"{extracted_block}"
        f"Metric to extract:\\n{user_prompt}\\n\\n"
        f"Retrieved financial report context:\\n{context}"
    )
```
