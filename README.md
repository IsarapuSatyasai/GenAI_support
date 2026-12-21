# LLM-Based PDF Page Selection Integration

Target project: [finance_extraction_data](https://github.com/IsarapuSatyasai/finance_extraction_data/tree/rag_v3)  
Target branch: \`rag_v3\`

Replace the rule-based \`select_pages\` node with \`select_pages_llm\`. The RAG node continues to receive the selected pages through the existing \`selected_pages\` state key. Replace the contents of the files below with the corresponding code.

## 1. \`src/core/graph/graph_workflow.py\`

Replace the complete file:

\`\`\`python
"""Graph builder — primary extraction, then optional RAG recovery."""

from langgraph.graph import StateGraph, START, END
from mlflow.models import set_model

from graph.graph_state import FinancialGraphState
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.connect_llm import connect_llm
from nodes.select_pages_llm import select_pages_llm
from nodes.answer_questions import answer_questions
from nodes.rag_recovery import rag_recovery
from nodes.confidence_refinement import confidence_refinement
from nodes.create_excel_output import create_excel_output


def build_graph():
    workflow = StateGraph(FinancialGraphState)

    workflow.add_node("read_creditlens_template", read_creditlens_template)
    workflow.add_node("annual_report_parser", annual_report_parser)
    workflow.add_node("source_language", source_language)
    workflow.add_node("connect_llm", connect_llm)
    workflow.add_node("select_pages_llm", select_pages_llm)
    workflow.add_node("answer_questions", answer_questions)
    workflow.add_node("rag_recovery", rag_recovery)
    workflow.add_node("confidence_refinement", confidence_refinement)
    workflow.add_node("create_excel_output", create_excel_output)

    workflow.add_edge(START, "read_creditlens_template")
    workflow.add_edge("read_creditlens_template", "annual_report_parser")
    workflow.add_edge("annual_report_parser", "source_language")
    workflow.add_edge("source_language", "connect_llm")
    workflow.add_edge("connect_llm", "select_pages_llm")
    workflow.add_edge("select_pages_llm", "rag_recovery")
    workflow.add_edge("rag_recovery", "confidence_refinement")
    workflow.add_edge("confidence_refinement", "create_excel_output")
    workflow.add_edge("create_excel_output", END)

    return workflow.compile()


set_model(build_graph())
\`\`\`

## 2. \`src/core/nodes/select_pages_llm.py\`

Replace the complete file. The selector sends truncated text to the page-selection LLM, but retains the full original page text for RAG. It also returns the shared \`selected_pages\` field and generic \`categories\` metadata expected by the existing RAG node.

\`\`\`python
"""Select relevant annual report pages using an LLM in batches."""

from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 12000
CONFIDENCE_THRESHOLD = 0.70


class PageDecision(BaseModel):
    """Structured decision for one annual report page."""

    page_number: int = Field(
        description="Original physical PDF page number."
    )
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
            "balance_sheet, cash_flow, changes_in_equity, notes, "
            "accounting_policies, auditor_report, or company_metadata."
        )
    )
    matched_metrics: List[str] = Field(
        default_factory=list,
        description="CreditLens template variables supported by this page."
    )
    reason: str = Field(
        description="Explanation based on the actual page content."
    )


class BatchPageSelectionDecision(BaseModel):
    """Structured decisions for a batch of PDF pages."""

    decisions: List[PageDecision] = Field(
        description="One independent decision for every supplied PDF page."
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


def _build_messages(batch_content, template_metrics):
    """Build the LLM prompt for a batch of PDF pages."""

    system_prompt = """
You are an expert financial document analyst.

Determine whether each annual report PDF page is relevant
to extracting information for the supplied CreditLens template.

Evaluate every page independently using the supplied template
metrics and the actual page content.

A page is relevant if it contains:
- Financial statement values or tables.
- Notes supporting metrics in the template.
- Accounting policies needed to interpret template metrics.
- Changes in equity or cash flow information relevant to the template.
- Auditor or company metadata requested by the template.
- A continuation of a relevant statement, table, or note.

Use the metric names, descriptions, formulas, and remarks from
the template. Do not rely only on exact wording: equivalent
accounting terminology may support a template metric.

Do not select a page merely because it contains generic
financial terminology. Do not invent information absent
from the page.

Return exactly one decision for every supplied page.
Preserve the original physical PDF page number.
"""

    pages_text = "\n\n".join(
        f"""
PDF PAGE NUMBER: {item["page_number"]}

PAGE CONTENT:
{item["text"]}
"""
        for item in batch_content
    )

    human_prompt = f"""
CreditLens template metrics:
{template_metrics}

Evaluate the following PDF pages independently:

{pages_text}
"""

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Select relevant PDF pages using the connected LLM in batches."""

    llm = state.get("llm")
    pdf_pages = state.get("pdf_pages", [])
    excel_data = state.get("excel_data", [])
    errors = list(state.get("errors", []) or [])

    if llm is None:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + [
                "LLM is not available. Run connect_llm before page selection."
            ],
        }

    if not pdf_pages:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No parsed PDF pages were provided."],
        }

    if not excel_data:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + [
                "No CreditLens template metrics were provided."
            ],
        }

    template_metrics = _build_template_context(excel_data)

    if not template_metrics:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + [
                "No usable CreditLens template variables were found."
            ],
        }

    structured_llm = llm.with_structured_output(
        BatchPageSelectionDecision
    ).with_retry(
        wait_exponential_jitter=True,
        stop_after_attempt=3,
    )

    selected_pages = []
    page_decisions = []

    for start in range(0, len(pdf_pages), BATCH_SIZE):
        batch_pages = pdf_pages[start:start + BATCH_SIZE]
        batch_content = []

        for index, page in enumerate(batch_pages, start=start):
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
            full_text = str(page_text).strip()

            if not full_text:
                errors.append(
                    f"Page {page_number}: No text available for evaluation."
                )
                continue

            batch_content.append({
                "page_number": page_number,
                "text": full_text[:MAX_PAGE_CHARACTERS],
                "full_text": full_text,
                "page_record": page_record,
            })

        if not batch_content:
            continue

        try:
            response = structured_llm.invoke(
                _build_messages(batch_content, template_metrics)
            )

            decision_map = {
                decision.page_number: decision
                for decision in response.decisions
            }

            expected_page_numbers = {
                item["page_number"] for item in batch_content
            }
            returned_page_numbers = set(decision_map)

            missing_pages = expected_page_numbers - returned_page_numbers
            unexpected_pages = returned_page_numbers - expected_page_numbers

            if missing_pages:
                errors.append(
                    f"Batch starting at page "
                    f"{batch_content[0]['page_number']}: "
                    f"Missing decisions for pages {sorted(missing_pages)}."
                )

            if unexpected_pages:
                errors.append(
                    f"Batch starting at page "
                    f"{batch_content[0]['page_number']}: "
                    f"Unexpected page numbers {sorted(unexpected_pages)}."
                )

            for item in batch_content:
                page_number = item["page_number"]
                decision = decision_map.get(page_number)

                if decision is None:
                    continue

                page_record = item["page_record"]
                decision_data = decision.model_dump()

                page_record.update({
                    "page_number": page_number,
                    "text": item["full_text"],
                    "page_content": item["full_text"],
                    "selected": decision.is_relevant,
                    "categories": decision.categories,
                    "matched_metrics": decision.matched_metrics,
                    "selection_reason": decision.reason,
                    "relevance_score": decision.confidence,
                    "llm_selected": decision.is_relevant,
                    "llm_confidence": decision.confidence,
                    "llm_categories": decision.categories,
                    "llm_matched_metrics": decision.matched_metrics,
                    "llm_selection_reason": decision.reason,
                })

                page_decisions.append(decision_data)

                if (
                    decision.is_relevant
                    and decision.confidence >= CONFIDENCE_THRESHOLD
                ):
                    selected_pages.append(page_record)

                print(
                    f"Page {page_number}: "
                    f"selected={decision.is_relevant}, "
                    f"confidence={decision.confidence}"
                )

        except Exception as exc:
            errors.append(
                f"Batch starting at page "
                f"{batch_content[0]['page_number']} failed: {exc}"
            )

    selected_pages.sort(key=lambda page: page["page_number"])
    page_decisions.sort(key=lambda item: item["page_number"])

    print("Batch size:", BATCH_SIZE)
    print("Total PDF pages:", len(pdf_pages))
    print("LLM evaluated pages:", len(page_decisions))
    print("LLM selected page count:", len(selected_pages))
    print(
        "LLM selected page numbers:",
        [page["page_number"] for page in selected_pages],
    )

    if not selected_pages:
        errors.append(
            "LLM page selection returned no pages. "
            "Review the page decisions and confidence threshold."
        )

    return {
        "selected_pages": selected_pages,
        "llm_page_decisions": page_decisions,
        "errors": errors,
    }
\`\`\`

## 3. \`src/core/graph/graph_state.py\`

Replace the complete file:

\`\`\`python
"""Graph state for financial spreading."""

from typing import List, Dict, Any, Optional

from typing_extensions import TypedDict
from langchain_openai import AzureChatOpenAI


class Metric(TypedDict):
    worksheet: str
    variable: str
    description: str
    formula: str | None
    remarks: str | None


class FinancialGraphState(TypedDict, total=False):
    excel_path: str
    pdf_source: str
    output_path: str
    pdf_file_name: str

    excel_data: List[Metric]
    pdf_pages: List[Dict[str, Any]]
    source_language: str
    llm: Optional[AzureChatOpenAI]
    selected_pages: List[Dict[str, Any]]
    llm_page_decisions: List[Dict[str, Any]]

    original_answers: List[Dict[str, Any]]
    refined_answers: List[Dict[str, Any]]
    answers: List[Dict[str, Any]]
    years: List[int]
    answers_by_year: Dict[int, List[Dict[str, Any]]]

    rag_collection_name: Optional[str]
    rag_config: Optional[Dict[str, Any]]
    use_rag: bool
    rag_context: Optional[str]

    refinement_attempt: int
    errors: List[str]
    extraction_completed: bool
    categorized_pages: Dict[str, List[int]]
\`\`\`

## 4. \`src/core/nodes/connect_llm.py\`

No functional change is required in this file. Keep the existing implementation. It must execute before \`select_pages_llm\` so the selector receives the initialized LLM in graph state.

For reference, the current implementation is:

\`\`\`python
"""Node: Connect to LLM.

Initialises the Azure OpenAI chat model and validates the connection.
"""

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage

from config import get_settings
from graph.graph_state import FinancialGraphState


def connect_llm(state: FinancialGraphState) -> dict:
    """Initialise AzureChatOpenAI and validate the connection."""

    settings = get_settings()

    try:
        llm = AzureChatOpenAI(
            azure_deployment=settings.azure_openai_deployment,
            api_version=settings.azure_openai_api_version,
            top_p=settings.llm_top_p,
            seed=settings.llm_seed,
        )

        llm.with_retry(
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        ).invoke([HumanMessage(content="ping")])

        return {
            "llm": llm,
            "errors": state.get("errors", []),
        }

    except Exception as exc:
        return {
            "llm": None,
            "errors": state.get("errors", []) + [
                f"LLM connection error: {exc}"
            ],
        }
\`\`\`

## RAG compatibility

**File:** \`src/core/nodes/rag_recovery.py\`

Do not replace or modify this file for the page-selection integration. It already reads the selected pages from:

\`\`\`python
state.get("selected_pages", []) or []
\`\`\`

The updated selector returns that exact key and retains the full page text. It also supplies \`categories\` and \`page_number\` metadata used downstream.

## Run and validate

1. Replace the three changed files with the code above. Keep \`connect_llm.py\` unchanged.
2. Ensure the graph imports and registers \`select_pages_llm\`, not the old \`select_pages\`.
3. Run the workflow on the same annual reports used to test the rule-based selector.
4. Compare selected page numbers, missed relevant pages, irrelevant selections, continuation pages, and downstream extraction accuracy.
5. Inspect \`llm_page_decisions\` and \`errors\` when reviewing selection results.

The old \`src/core/nodes/select_pages.py\` can remain in the repository for comparison and rollback. It must not be connected in the production graph.
