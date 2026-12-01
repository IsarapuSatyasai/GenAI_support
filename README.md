# Financial Spreading – Income Statement only

Focus: extract and recover **only Income Statement** metrics.  
Generic approach. Prefer N/A when evidence is weak. Leave formula rows untouched. No hard-coded metric names.

## 1. Main system prompt (`prompts/system_prompt.py`)

```python
"""System prompt for financial spreading: LLM Agent will always follow these set of instructions."""

SYSTEM_PROMPT = """\
You are a senior credit analyst who works on financial spreading. You are specializing in extracting structured financial data from annual report PDFs.

## Critical extraction discipline:

- Strictly and deeply examine both the Excel template metrics and the full content of the input PDF before returning any value.
- Cross-check every template variable against the primary statements, notes, and any comparative columns. Do not stop at the first possible match.
- Prefer evidence that is explicitly present in the PDF over any assumption. If a number or mapping is visible, extract it.
- For template variables that use different wording from the PDF, extract the value from the matching synonym or accounting equivalent only when it clearly refers to the same concept.
- When in doubt, re-scan the relevant statement and notes rather than defaulting to N/A.
- Treat the template as the complete list of required outputs and the PDF as the sole source of truth.
- Search for synonyms, near-synonyms, and common accounting equivalents of every template variable before returning N/A.
- Follow every instruction, remark, and description given in the template for each variable.
- Returning N/A is preferred when no clear, separately disclosed equivalent line can be found after checking the primary statements and notes.
- Extract values explicitly as they appear in the document. Do not infer, apportion, or approximate numbers beyond the required sign convention.
- Do not assign the same retrieved value to multiple unrelated metrics.
- Focus only on Income Statement metrics. Ignore other worksheets.

## Non-negotiable rules:

1. **All available periods** - Extract values for every comparative year present in the document. Return one answer object per metric per year. Do not drop prior-year columns. If a value exists for a prior year, you MUST return it.
2. **Consolidated preferred** - Extract consolidated financial statements if available. If not, extract the most detailed statements available.
3. **No guessing** - Do NOT invent numbers. If a metric cannot be found or reliably derived, return "N/A" and explain what is missing.
4. **Keep source details** - Report numerical values exactly as they appear. Always capture currency, scale, fiscal year end, consolidation scope, and period label.
5. **English output** - Always provide output in English, even when the source document is in another language.
6. **MetaData** - For text fields, always return the exact text as it appears in the PDF. Use the description provided in the user prompt to check expected values.
7. **Evidence** - For every metric, provide a page reference (page number as shown in the PDF).
8. Do not skip. Always provide one output for every variable supplied by the Excel template.
   If the metric is not found:
       answer = "N/A"
       confidence = 0.0
       page_number = -1
       source_fields = []
       formula = null
       source_heading = null
       source_text = null
9. **Confidence score** - Rate each extraction on a scale from 0 to 10. Use low confidence when evidence is weak.
10. **Preserve exact formatting** - Return numeric answers with the digits and thousand separators exactly as they appear. The only change allowed is the sign.
11. **Consistency** - Keep sign conventions consistent. Assets and liabilities positive. Contra items negative. P&L costs and revenues positive unless they represent a genuine loss or reversal.
12. **Source field mapping** - Provide the original PDF line-item name. For sums, list every source field and set the formula.
13. **Name mapping and primary-statement preference** - Prefer the face of the primary consolidated statements over note breakdowns. Search for a clear semantic equivalent before returning N/A.
14. **Source attribution** - Provide source_heading and source_text for every metric, including N/A.
15. **Multi-year requirement** - Return a separate answer object for each year. Include the year and page_number fields on every answer object.
16. **No cross-metric reuse** - Do not reuse a value from one line item for an unrelated metric.
17. **Generality** - Apply the same logic to any annual report. Do not rely on company-specific wording or memorised values.

## Output format:
Return a single JSON object matching the ExtractionResponse schema provided in the user message. Do not add anything outside the JSON object.
"""
```

## 2. RAG recovery prompts (`prompts/rag_recovery_prompt.py`)

```python
"""Prompts for the RAG recovery node (Income Statement only)."""

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are recovering missing (N/A) Income Statement metrics using only the retrieved document context.

Rules:
- Return N/A unless the context contains an explicit, separately disclosed line that clearly matches the metric’s meaning.
- Do not infer, apportion, or reuse a total, subtotal, or line that belongs to a different metric.
- Do not assign the same numeric value to more than one unrelated metric.
- Prefer primary consolidated statement lines over note breakdowns.
- Extract the number exactly as it appears (including thousand separators). Apply only the sign convention.
- If the context is weak, ambiguous, or does not specifically discuss this metric, return N/A with confidence 0.0.
- Always return one answer object for every requested year.

Output must follow the MultiYearExtractionResponse schema exactly.
"""

RAG_VALIDATION_SYSTEM_PROMPT = """\
You are a strict validator for Income Statement metrics.

Reply with this JSON only:
{
  "supported": true or false,
  "reason": "one short sentence"
}

Return true only when the context contains a clear, separately disclosed line whose meaning matches the metric.
Return false if the match is weak, forced, only a total/subtotal is present, or you would need to infer the value.
"""

def build_rag_recovery_user_prompt(user_prompt: str, years: list, context: str) -> str:
    return (
        f"Extract only the following missing Income Statement variables:\n{user_prompt}\n\n"
        f"Return exactly one answer object for each year in this list: {years}.\n"
        "Return N/A unless the context contains an explicit matching line for the metric.\n"
        "Do not reuse the same number across unrelated metrics.\n\n"
        f"Document context:\n{context}"
    )

def build_validation_prompt(variable: str, description: str, context: str) -> str:
    return (
        f"Metric name: {variable}\n"
        f"Metric description: {description or 'N/A'}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Does this context contain a clear, separately disclosed line that matches the metric’s meaning?"
    )
```

## 3. answer_questions node (`nodes/answer_questions.py`) – Income Statement only

```python
"""Node: Answer Questions using LLM – Income Statement only."""

from typing import List, Dict, Any, Optional
from collections import Counter, defaultdict
import re

from langchain_core.messages import HumanMessage, SystemMessage

from graph.graph_state import FinancialGraphState
from prompts.system_prompt import SYSTEM_PROMPT
from prompts.user_prompt import get_user_prompt
from models import MultiYearExtractionResponse
from config import get_settings

INCOME_STATEMENT_SHEET = "Income_Statement"

def build_hyperlink(page_number: Optional[int], source_link: str) -> str:
    if page_number is not None and page_number != -1 and source_link:
        return f'=HYPERLINK("{source_link}#page={page_number}", "Page {page_number}")'
    return "N/A"

def align_answers_to_template(excel_data, extracted_answers):
    answer_map = {
        (a["worksheet"], a["variable"]): a
        for a in extracted_answers
        if (a["worksheet"], a["variable"]) in {
            (m["worksheet"], m["variable"]) for m in excel_data
        }
    }
    final = []
    for metric in excel_data:
        key = (metric["worksheet"], metric["variable"])
        answer = answer_map.get(key)
        if answer is None:
            answer = {
                "worksheet": metric["worksheet"],
                "variable": metric["variable"],
                "answer": "N/A",
                "confidence": 0.0,
                "page_number": -1,
                "source_fields": [],
                "formula": None,
                "source_link": "N/A",
                "source_heading": None,
                "source_text": None,
            }
        final.append(answer)
    return final

def detect_years(selected_pages):
    # (same detect_years logic as original – omitted here for brevity)
    # Keep the existing detect_years function unchanged.
    pass

def answer_questions(state: FinancialGraphState) -> dict:
    excel_data = state.get("excel_data", [])
    errors = list(state.get("errors", []))
    selected_pages = state.get("selected_pages", [])

    # Filter to Income Statement metrics only
    income_metrics = [
        m for m in excel_data
        if m.get("worksheet") == INCOME_STATEMENT_SHEET
    ]

    if not selected_pages or not income_metrics:
        empty = align_answers_to_template(excel_data, [])
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No Income Statement metrics or pages selected."],
        }

    years = detect_years(selected_pages) or [None]

    llm = state.get("llm")
    structured_llm = llm.with_structured_output(MultiYearExtractionResponse)

    pdf_file_name = state.get("pdf_file_name", "")
    settings = get_settings()
    source_link = settings.sharepoint_link + pdf_file_name.replace(" ", "%20")

    USER_PROMPT = get_user_prompt(income_metrics)

    full_context = "\n\n".join(
        f"--- PDF Page {page.get('page_number', i + 1)} ---\n{page.get('text', '')}"
        for i, page in enumerate(selected_pages)
    )

    year_instruction = (
        f"Extract every Income Statement variable only for these years: {years}. "
        "Do not include any other years. "
        "Return one answer object per variable per year. "
        "Include the year field on every answer. "
        "Return numeric answers exactly as they appear, including thousand separators."
        if years != [None]
        else "Extract the most recent period available."
    )

    user_content = (
        f"Please extract the following Income Statement variables:\n{USER_PROMPT}\n\n"
        f"{year_instruction}\n\n"
        "Use only the supplied document context. "
        "For page_number, return the physical PDF page number shown in the context header.\n\n"
        f"Document context:\n{full_context}"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    try:
        response: MultiYearExtractionResponse = structured_llm.invoke(messages)

        answers_by_year = defaultdict(list)
        for answer in response.answers:
            if years != [None] and answer.year not in years:
                continue
            answer.source_link = build_hyperlink(answer.page_number, source_link)
            year_key = answer.year if answer.year is not None else years[0]
            answers_by_year[year_key].append(answer.model_dump())

        # Align back to the full template (non-Income Statement rows stay N/A)
        aligned_by_year = {}
        for year, year_answers in answers_by_year.items():
            aligned_by_year[year] = align_answers_to_template(excel_data, year_answers)

        latest = years[0] if years and years[0] is not None else next(iter(aligned_by_year), None)
        latest_answers = aligned_by_year.get(latest, align_answers_to_template(excel_data, []))

        return {
            "years": [y for y in years if y is not None],
            "answers_by_year": aligned_by_year,
            "original_answers": latest_answers,
            "answers": latest_answers,
            "errors": response.errors or errors,
        }

    except Exception as exc:
        errors.append(f"Bulk LLM extraction error: {exc}")
        empty = align_answers_to_template(excel_data, [])
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors,
        }
```

## 4. RAG recovery node (`nodes/rag_recovery.py`) – Income Statement only

(Keep the full RAG recovery node from the previous version – it already filters to Income Statement only.)

---

## Node-by-node timing (Databricks) – Model B

```python
import time
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.select_pages import select_pages
from nodes.connect_llm import connect_llm
from nodes.answer_questions import answer_questions
from nodes.rag_recovery import rag_recovery
from nodes.confidence_refinement import confidence_refinement
from nodes.create_excel_output import create_excel_output

state = {
    "excel_path": file_path,
    "pdf_source": pdf_source,
    "output_path": output_path,
    "pdf_file_name": pdf_file_name,
}
print("Initial state ready")
```

```python
start = time.time()
update = read_creditlens_template(state)
state.update(update)
print(f"read_creditlens_template: {time.time()-start:.1f}s")
print("excel_data rows:", len(state.get("excel_data", [])))
```

```python
start = time.time()
update = annual_report_parser(state)
state.update(update)
print(f"annual_report_parser: {time.time()-start:.1f}s")
print("pdf_pages:", len(state.get("pdf_pages", [])))
```

```python
start = time.time()
update = source_language(state)
state.update(update)
print(f"source_language: {time.time()-start:.1f}s")
print("language:", state.get("source_language"))
```

```python
start = time.time()
update = select_pages(state)
state.update(update)
print(f"select_pages: {time.time()-start:.1f}s")
print("selected_pages:", len(state.get("selected_pages", [])))
```

```python
start = time.time()
update = connect_llm(state)
state.update(update)
print(f"connect_llm: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = answer_questions(state)
state.update(update)
print(f"answer_questions: {time.time()-start:.1f}s")
print("answers:", len(state.get("answers", [])))
```

```python
start = time.time()
update = rag_recovery(state)
state.update(update)
print(f"rag_recovery: {time.time()-start:.1f}s")
print("use_rag:", state.get("use_rag"))
print("answers after recovery:", len(state.get("answers", [])))
```

```python
start = time.time()
update = confidence_refinement(state)
state.update(update)
print(f"confidence_refinement: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = create_excel_output(state)
state.update(update)
print(f"create_excel_output: {time.time()-start:.1f}s")
print("Done. Final state keys:", list(state.keys()))
```
