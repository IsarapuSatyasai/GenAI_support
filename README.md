### graph/llm_page_selection_state.py
```python

"""State schema for experimental LLM page selection."""

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict
from langchain_openai import AzureChatOpenAI


class LLMPageSelectionState(TypedDict, total=False):
    """State shared by the experimental page selection graph."""

    # Inputs
    excel_path: str
    pdf_source: str
    output_path: str
    pdf_file_name: str

    # Shared processing results
    excel_data: List[Dict[str, Any]]
    pdf_pages: List[Any]
    source_language: str
    llm: Optional[AzureChatOpenAI]
    errors: List[str]

    # Existing selector outputs
    selected_pages: List[Dict[str, Any]]
    baseline_selected_pages: List[Dict[str, Any]]
    categorized_pages: Dict[str, List[int]]

    # LLM selector outputs
    llm_selected_pages: List[Dict[str, Any]]
    llm_page_decisions: List[Dict[str, Any]]
    llm_selection_errors: List[str]

    # Comparison output
    page_selection_comparison: Dict[str, Any]

```

### nodes/select_pages_llm.py
```python

"""Select relevant annual report pages using an LLM."""

from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.llm_page_selection_state import LLMPageSelectionState


class PageSelectionDecision(BaseModel):
    """Structured decision for one annual report page."""

    is_relevant: bool = Field(
        description="Whether the page is relevant to financial spreading."
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description="Confidence in the page selection decision."
    )
    categories: List[str] = Field(
        default_factory=list,
        description=(
            "Relevant categories such as income_statement, "
            "balance_sheet, cash_flow, notes, accounting_policies, "
            "auditor_report, or company_metadata."
        )
    )
    matched_metrics: List[str] = Field(
        default_factory=list,
        description="CreditLens template variables supported by this page."
    )
    reason: str = Field(
        description="Explanation based on the actual page content."
    )


def _get_page_number(page, index):
    """Get the physical PDF page number."""

    if page.get("page_number") is not None:
        try:
            return int(page["page_number"])
        except (TypeError, ValueError):
            pass

    metadata = page.get("metadata", {})

    if isinstance(metadata, dict):
        page_number = metadata.get("page_number")

        if page_number is not None:
            try:
                return int(page_number)
            except (TypeError, ValueError):
                pass

        metadata_page = metadata.get("page")

        if metadata_page is not None:
            try:
                return int(metadata_page) + 1
            except (TypeError, ValueError):
                pass

    return index + 1


def _build_template_context(excel_data):
    """Prepare CreditLens metrics for the LLM."""

    metrics = []

    for metric in excel_data:
        variable = str(metric.get("variable") or "").strip()

        if not variable:
            continue

        metrics.append({
            "worksheet": metric.get("worksheet", ""),
            "variable": variable,
            "description": metric.get("description", ""),
            "formula": metric.get("formula", ""),
            "remarks": metric.get("remarks", ""),
        })

    return metrics


def _build_messages(page_number, page_text, template_metrics):
    """Build the LLM prompt for an individual PDF page."""

    system_prompt = """
You are an expert financial document analyst.

Determine whether an annual report PDF page is relevant to
extracting information for a CreditLens financial spreading template.

Evaluate the page using the supplied CreditLens metrics and
the actual content of the page.

Consider:
- Income statements and profit and loss information
- Balance sheets and financial position
- Cash flow statements
- Changes in equity
- Financial statement notes
- Accounting policies relevant to financial figures
- Auditor reports
- Company information relevant to the financial report

Consider tables, financial figures, explanatory notes, and
continuation pages.

Do not select a page merely because it contains generic
financial terminology.

A page can be relevant even when its terminology differs
from the CreditLens variable names, provided its context
supports the financial information required.

Do not invent information that is absent from the page.
If evidence is unclear, do not confidently classify it as relevant.

Return:
- Whether the page is relevant
- Confidence between 0 and 1
- Relevant categories
- Matching CreditLens template variables
- A concise explanation based on page evidence
"""

    human_prompt = f"""
Evaluate PDF page number: {page_number}

CreditLens template metrics:
{template_metrics}

PDF page content:
{page_text}

Decide whether this page should be retained for financial
spreading extraction.
"""

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def select_pages_llm(state: LLMPageSelectionState) -> dict:
    """Select relevant PDF pages using the connected LLM."""

    llm = state.get("llm")
    pdf_pages = state.get("pdf_pages", [])
    excel_data = state.get("excel_data", [])
    errors = []

    if llm is None:
        return {
            "llm_selected_pages": [],
            "llm_page_decisions": [],
            "llm_selection_errors": [
                "LLM is not available. Run connect_llm first."
            ],
        }

    if not pdf_pages:
        return {
            "llm_selected_pages": [],
            "llm_page_decisions": [],
            "llm_selection_errors": ["No parsed PDF pages were provided."],
        }

    if not excel_data:
        return {
            "llm_selected_pages": [],
            "llm_page_decisions": [],
            "llm_selection_errors": [
                "No CreditLens template metrics were provided."
            ],
        }

    template_metrics = _build_template_context(excel_data)
    structured_llm = llm.with_structured_output(PageSelectionDecision)

    selected_pages = []
    page_decisions = []

    for index, page in enumerate(pdf_pages):
        if isinstance(page, dict):
            page_record = dict(page)
            page_text = (
                page.get("text")
                or page.get("page_content")
                or ""
            )
        else:
            page_record = {
                "metadata": getattr(page, "metadata", {}) or {}
            }
            page_text = getattr(page, "page_content", "") or ""

        page_number = _get_page_number(page_record, index)
        page_text = str(page_text).strip()

        if not page_text:
            errors.append(
                f"Page {page_number}: No text available for evaluation."
            )
            continue

        try:
            decision = structured_llm.invoke(
                _build_messages(
                    page_number,
                    page_text[:12000],
                    template_metrics,
                )
            )

            if isinstance(decision, BaseModel):
                decision_data = decision.model_dump()
            else:
                decision_data = decision

            page_record.update({
                "page_number": page_number,
                "text": page_text,
                "page_content": page_text,
                "llm_selected": decision_data["is_relevant"],
                "llm_confidence": decision_data["confidence"],
                "llm_categories": decision_data["categories"],
                "llm_matched_metrics": decision_data["matched_metrics"],
                "llm_selection_reason": decision_data["reason"],
            })

            page_decisions.append({
                "page_number": page_number,
                **decision_data,
            })

            if decision_data["is_relevant"]:
                selected_pages.append(page_record)

            print(
                f"Page {page_number}: "
                f"selected={decision_data['is_relevant']}, "
                f"confidence={decision_data['confidence']}"
            )

        except Exception as exc:
            errors.append(
                f"Page {page_number}: LLM evaluation failed: {exc}"
            )

    print("LLM selected page count:", len(selected_pages))
    print(
        "LLM selected page numbers:",
        [page["page_number"] for page in selected_pages],
    )

    return {
        "llm_selected_pages": selected_pages,
        "llm_page_decisions": page_decisions,
        "llm_selection_errors": errors,
    }

```

