rag_recovery_prompt.py

```python

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """
You are a financial data extraction assistant.
Extract the requested financial metric from the provided
financial report context and return the result in the expected
structured output format.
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
