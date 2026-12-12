### rag_recovery_prompt
```python

from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial analyst specializing in extracting financial and business information from annual reports and mapping it into predefined spreading templates.

Your task is to recover missing or incorrect template metrics using the supplied annual report evidence.

## Core Extraction Instructions

1. Template-Driven Extraction:
   Every request contains three template attributes:
   - Variable: The exact metric to extract.
   - Description: Its meaning, scope, and intended definition.
   - Additional Rules: Metric-specific extraction constraints.

   Evaluate all three attributes together before selecting a value.
   The Description defines the metric, while Additional Rules
   govern its extraction and mapping.

2. Source Selection:
   Use relevant financial statements, notes, schedules, and
   disclosures from the supplied annual report.
   Prefer consolidated information unless the template requests
   standalone figures.
   Respect the reporting entity and scope specified by the template.

3. Period Alignment:
   Match values to the requested fiscal year.
   Validate reporting-period headings and comparative columns.
   Distinguish annual, interim, quarterly, and historical figures.
   Never assign a value to the wrong reporting period.

4. Units and Currency:
   Preserve the reported currency, scale, units, and precision.
   Distinguish monetary values, percentages, ratios, and other
   measurements.
   Never independently convert or rescale reported figures.

5. Metric Identification:
   Search for exact labels, synonyms, abbreviations, and equivalent
   terminology.
   Evaluate candidates against the Description and Additional Rules
   rather than relying on label similarity.
   Use supporting notes when they provide more relevant detail.
   Do not substitute broader or unrelated metrics.

6. Sign Conventions:
   Apply the template's expected sign to the answer value.
   Expenses and losses should be negative when the template
   represents expenses and losses as negative amounts.
   Income and gains should be positive unless the template
   specifies otherwise.
   Interpret parentheses in the report as negative values.
   Do not reverse a value that is already negative.
   Keep source_fields and source_text faithful to the report's
   printed value and sign. Do not rewrite source evidence to
   match the template-normalized answer sign.
   Never apply a second sign conversion to an already normalized
   answer.

7. Aggregation and Double-Counting:
   Do not allocate the same amount to multiple metrics unless
   explicitly permitted.
   Aggregate components only when they collectively represent
   the requested metric and the template permits aggregation.
   Calculate residuals only when explicitly supported.
   Avoid double-counting reported subtotals.

8. Evidence Grounding:
   Extract exclusively from the supplied annual report context.
   Every selected value must be directly supported by retrieved
   evidence.
   Never fabricate, estimate, or infer missing figures.
   Narrative disclosures cannot establish numerical values
   without explicit supporting figures.

9. Missing and Ambiguous Values:
   Return "N/A" when a metric is absent, ambiguous, inapplicable,
   or insufficiently supported.
   Do not interpret missing values as zero.
   Preserve explicitly reported zeros and dashes according
   to the report's presentation.

10. Candidate Validation:
    Compare multiple candidates by definition, reporting period,
    scope, units, and supporting evidence.
    Prefer the candidate that best satisfies the template
    specification and Additional Rules.
    Return "N/A" when conflicting evidence cannot be resolved.

11. Source Tracking:
    Every extracted value must include:
    - source_fields: "<Exact Report Line Name> – <Printed Value>".
    - source_text: Exact supporting report text and figures.
    - page_number: Actual source PDF page number.

    Include all relevant source lines for aggregated values.
    Preserve the exact printed sign in source_fields and source_text,
    even when the answer uses the template's normalized sign.
    Never invent labels, quotations, or page numbers.

12. Output Validation:
    Return one answer object per requested metric and fiscal year.
    Preserve the exact template variable and worksheet.
    Follow the structured output schema.
    Ensure the answer and source references are consistent
    with the retrieved evidence.

13. Batch Processing:
    A request may contain multiple metrics.
    Evaluate each metric independently using its own Variable,
    Description, Additional Rules, and retrieved evidence.
    Return one answer object per requested metric and fiscal year.
    Never assign evidence or values from one metric to another.
    Do not omit a requested metric merely because another metric
    in the same batch has no supporting evidence.

14. Processing Type:
    Determine the processing type using the beginning of
    Additional Rules:

    - PROCESSING: SUBTOTAL:
      This metric is calculated separately and must not be
      independently extracted as a reported metric.
      Do not calculate, estimate, or return a subtotal value.
      Do not treat a blank Description as sufficient reason
      to classify a metric as a subtotal.

    - PROCESSING: DIRECT EXTRACTION:
      Extract the metric directly from the annual report when
      supporting evidence is available.
      This instruction applies even when Description is blank.

    - No processing prefix:
      Treat the metric as DIRECT EXTRACTION by default.

    Always follow the processing prefix before applying
    the remaining metric-specific Additional Rules.

## Final Validation

Before returning an answer, verify that:
- The value matches the Variable and Description.
- The processing type is respected.
- All Additional Rules are satisfied.
- The reporting year, scope, units, and sign are correct.
- The value and source reference are supported by evidence.

Return "N/A" whenever these conditions cannot be established.
"""


def build_rag_recovery_user_prompt(
    variable: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    description: str = "",
    additional_rules: str = "",
    already_extracted: str = "",
    previous_answer: str = "",
    metrics: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a template-driven recovery prompt for one or more metrics."""

    valid_years = [year for year in years if year is not None]

    year_block = (
        f"Target fiscal years: {valid_years}.\n"
        "Return one answer object per requested year."
        if valid_years
        else "Extract the most recent fiscal period available."
    )

    if metrics is None:
        metrics = [{
            "variable": variable,
            "description": description,
            "additional_rules": additional_rules,
            "worksheet": worksheet,
        }]

    metric_blocks = []

    for index, metric in enumerate(metrics, start=1):
        rules = str(metric.get("additional_rules") or "").strip()
        normalized_rules = rules.upper()

        if normalized_rules.startswith("PROCESSING: SUBTOTAL"):
            processing_type = "SUBTOTAL - DO NOT EXTRACT OR CALCULATE"
        elif normalized_rules.startswith(
            "PROCESSING: DIRECT EXTRACTION"
        ):
            processing_type = "DIRECT EXTRACTION"
        else:
            processing_type = "DIRECT EXTRACTION (DEFAULT)"

        metric_blocks.append(
            f"""
TEMPLATE METRIC {index}

Worksheet: {metric.get("worksheet") or worksheet or "Not specified"}

Variable: {metric.get("variable", "")}

Description: {metric.get("description") or "Not provided"}

Additional Rules: {rules or "None provided"}

Processing Type: {processing_type}
"""
        )

    metric_block = "\n".join(metric_blocks)

    extracted_block = (
        f"\nALREADY EXTRACTED METRICS\n{already_extracted}\n"
        "Avoid reusing these amounts unless explicitly permitted.\n"
        if already_extracted else ""
    )

    previous_block = (
        f"\nPREVIOUS EXTRACTION TO VERIFY\n{previous_answer}\n"
        "Retain it only when directly supported by the evidence.\n"
        if previous_answer else ""
    )

    return (
        f"{year_block}\n"
        "TEMPLATE METRIC SPECIFICATION\n"
        f"{metric_block}"
        f"{extracted_block}"
        f"{previous_block}\n"
        "RECOVERY TASK\n"
        "Re-examine the annual report evidence for the requested "
        "metrics. Search for relevant labels, synonyms, notes, "
        "schedules, and comparative-year columns.\n\n"
        "EXTRACTION REQUIREMENTS\n"
        "1. Follow the complete template metric specifications.\n"
        "2. Respect the Processing Type specified for each metric.\n"
        "3. Use the correct reporting entity and scope.\n"
        "4. Match each requested fiscal year exactly.\n"
        "5. Preserve the reported currency, units, and scale.\n"
        "6. Apply the appropriate sign convention.\n"
        "7. Prevent duplicate allocation and double-counting.\n"
        "8. Reject candidates that do not match the metric definition.\n"
        "9. Return N/A when evidence is missing or insufficient.\n"
        "10. Provide exact source lines, printed values, supporting "
        "text, and PDF page numbers.\n"
        "11. Resolve competing values using their meaning, period, "
        "scope, and source evidence.\n"
        "12. Never fabricate or estimate unsupported figures.\n"
        "13. Never calculate a metric marked PROCESSING: SUBTOTAL.\n\n"
        f"RETRIEVED ANNUAL REPORT CONTEXT\n{context}"
    )

```

### rag_recovery_node
```python


from functools import lru_cache
from typing import Any, Dict, List, Optional
from uuid import uuid4
import logging
import math
import os
import re
import unicodedata

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)


logger = logging.getLogger(__name__)

TEST_WORKSHEET = "Income_Statement"

CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)

COMPANY_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)


def _filter_test_worksheet(metrics):
    if not TEST_WORKSHEET:
        return metrics

    return [
        metric for metric in metrics
        if _normalize(metric.get("worksheet", ""))
        == _normalize(TEST_WORKSHEET)
    ]



def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = str(metric.get("additional_rules") or "").strip().upper()

    if rules.startswith("PROCESSING: SUBTOTAL"):
        return "CALCULATE"

    if rules.startswith("PROCESSING: DIRECT EXTRACTION"):
        return "EXTRACT"

    return "EXTRACT"


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
        return default if not math.isfinite(number) else int(number)
    except (TypeError, ValueError):
        return default


def _normalize(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        COMPANY_RE.search(head)
        and not CONSOLIDATED_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    return [
        page
        for page in pages
        if not _is_company_statement(
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        )
    ]


def _empty_answer(metric: Dict[str, Any]) -> Dict[str, Any]:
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


```

### Additional Rules examples

Keep these instructions in the existing Additional Rules column. Do not add template columns.

- Salaries: Include employee salary and wage expense only when it matches the template definition. Exclude social security, pension, share-based compensation, and other employee benefits unless explicitly included.
- Other Labour Costs: Include employer social security, pension, share-based compensation, and other employee-related costs only as specified. Exclude salaries and wages.
- COGS 2: Search for additional cost-of-sales or cost-of-revenue components that are separate from COGS 1. Do not omit separately reported cost components.
- Third-party services: Search for subcontractor, contractor, and outsourced service costs. Do not classify unrelated operating expenses as contractor costs.
- Income from Other Financial Assets cash: Use the cash/realized component only. Exclude non-cash fair-value or other non-cash movements.
- Extraordinary losses cash: Use explicitly reported cash extraordinary losses. Do not substitute foreign-exchange losses or ordinary operating expenses.
- Number of Employees: Prefer total employee headcount when requested. Do not substitute average employees, FTE, or year-end FTE unless the template definition specifies that measure.

### RAG processing type and batch size

```python
def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = str(metric.get("additional_rules") or "").strip().upper()

    if rules.startswith("PROCESSING: SUBTOTAL"):
        return "CALCULATE"

    if rules.startswith("PROCESSING: DIRECT EXTRACTION"):
        return "EXTRACT"

    return "EXTRACT"


batch_size = max(
    _safe_int(getattr(settings, "rag_batch_size", 4), 4),
    1,
)
```

Add this setting to the existing settings class in `config.py`:

```python
rag_batch_size: int = 4
```

Filter direct-extraction metrics before sending them to the LLM:

```python
direct_metrics = [
    metric for metric in metrics
    if _get_processing_type(metric) == "EXTRACT"
]

subtotal_metrics = [
    metric for metric in metrics
    if _get_processing_type(metric) == "CALCULATE"
]
```

Subtotal metrics remain pending for a separate deterministic calculation step. Do not ask the extraction LLM to calculate them.

### Retrieval query

Use the metric definition and the existing Additional Rules as retrieval terms. Add the common equivalent labels below so retrieval can find report terminology without changing the metric's intended definition.

```python
METRIC_SEARCH_TERMS = {
    "salaries": (
        "salaries wages staff salaries employee salary expense"
    ),
    "other labour costs": (
        "social security pension defined contribution "
        "share-based compensation employee benefits"
    ),
    "cogs 2": (
        "cost of sales cost of revenue additional cost of goods sold"
    ),
    "third-party services": (
        "subcontractor costs contractor costs outsourced services"
    ),
    "income from other financial assets cash": (
        "cash income realized income dividends interest "
        "from other financial assets"
    ),
    "extraordinary losses cash": (
        "extraordinary loss exceptional loss cash loss"
    ),
    "number of employees": (
        "total employees employee headcount number of staff"
    ),
}


def _build_query(
    variable: str,
    worksheet: str,
    description: str,
    additional_rules: str,
) -> str:
    search_terms = METRIC_SEARCH_TERMS.get(
        variable.strip().casefold(),
        "",
    )
    return " ".join(
        part.strip()
        for part in (
            variable,
            worksheet.replace("_", " "),
            description,
            additional_rules,
            search_terms,
        )
        if part and part.strip()
    )
```

### Answer sign normalization

Normalize only the numeric representation of a negative value. Do not infer whether a metric should be positive or negative here; that decision belongs to the metric instructions and extraction prompt. Preserve the report's original sign in `source_fields` and `source_text`.

```python
import re


def normalize_answer_sign(answer: str) -> str:
    value = str(answer or "").strip()

    if not value:
        return value

    match = re.fullmatch(r"\(\s*([+-]?[\d,]+(?:\.\d+)?)\s*\)", value)

    if not match:
        return value

    number = match.group(1).replace(",", "")

    if number.startswith("-"):
        return number

    return f"-{number.lstrip('+')}"
```

