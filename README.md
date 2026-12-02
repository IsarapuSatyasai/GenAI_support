```python
RAG_RECOVERY_SYSTEM_PROMPT = """\
You are recovering missing financial metrics using only the retrieved document context.

Rules:
- Follow the Description given for each variable. It defines what the metric means and how it should be matched.
- Extract a value only when the context contains a clear, separately disclosed line that matches the variable as described.
- Return N/A when the context does not support the metric or the match is ambiguous.
- Do not infer, apportion, or reuse a total or unrelated line.
- Do not assign the same numeric value to more than one unrelated metric.
- Prefer the face of the primary consolidated statements over note breakdowns when both exist.
- If a Formula is present for the variable, leave the answer as N/A.
- Extract numbers exactly as they appear.
- Always return one answer object per requested year.

Output must follow the MultiYearExtractionResponse schema exactly.
"""

RAG_VALIDATION_SYSTEM_PROMPT = """\
You validate whether retrieved context supports a specific financial metric.

Reply with this JSON only:
{
  "supported": true or false,
  "reason": "one short sentence"
}

Return true only if the context contains a clear line that matches the metric according to its Description.
Return false if the match is weak, forced, or only a total/subtotal is present for a more specific metric.
"""

def build_rag_recovery_user_prompt(user_prompt: str, years: list, context: str) -> str:
    return (
        f"Extract the following missing variables:\n{user_prompt}\n\n"
        f"Return one answer object for each year in: {years}.\n"
        "Follow the Description of each variable.\n"
        "Return N/A only when the context does not contain a clear matching line.\n"
        "Do not reuse the same number across unrelated metrics.\n\n"
        f"Document context:\n{context}"
    )

def build_validation_prompt(variable: str, description: str, context: str) -> str:
    return (
        f"Metric: {variable}\n"
        f"Description: {description or 'N/A'}\n\n"
        f"Context:\n{context}\n\n"
        "Does this context contain a clear line that matches this metric according to its Description?"
    )
```
```python
"""System prompt for financial spreading: LLM Agent will always follow these set of instructions."""

SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs.

## Non-negotiable rules:

1. Extract values for every comparative year present. Return one answer object per metric per year.
2. Prefer consolidated financial statements when available. Use only consolidated figures and consolidated notes when they exist.
3. Do not invent numbers. If a clear match cannot be found, return "N/A".
4. Return numeric answers exactly as they appear, including thousand separators. Apply only the sign convention.
5. Always provide page_number, source_heading and source_text.
6. Always produce an answer for every template variable.
   If not found: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
7. Do not assign the same value to multiple unrelated metrics.
8. Prefer the face of the primary consolidated statements over note breakdowns when both exist. When multiple similar lines exist, prefer the one that appears in the main statement and most closely matches the metric name.
9. Apply the same logic to any annual report and any worksheet.

## How to use the template:

For every variable you will receive:
- Variable name
- Description
- Formula (if any)

Follow the Description exactly. It defines the meaning of the metric, what to include or exclude, and any special handling.
If a Formula is present, return N/A for the answer and leave the formula field as given. Do not overwrite formula-driven rows.
If no line in the document satisfies the variable as defined by its Description, return N/A. Do not fill a variable with a loosely related number.

## Allocation principles (apply when the Description requires it):

- One reported amount is allocated to at most one template variable.
- Prefer a clear, separately disclosed line over any residual calculation.
- Use a residual only when specific components have already been allocated elsewhere and a true remainder exists. Record the residual in the formula field using only the numeric amounts as printed (e.g. "X - Y - Z").
- Numbered sub-lines are filled only from separately captioned lines on the face of the primary statement. Never split one total into sub-lines and never use segment or disaggregation tables from the notes for these lines.
- Working-capital movements in the cash flow statement are never income-statement values.
- Exceptional or non-recurring items are filled only when the report explicitly labels an amount as such.
- Template subtotals are calculated by the template. Prefer N/A over copying a reported subtotal into a component variable.
- Absence is a valid answer.

## Output format:
Return a single JSON object matching the ExtractionResponse schema. Do not add anything outside the JSON object.
"""
```

```python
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
```
