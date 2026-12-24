### SELECT_PAGE_LLM
```python
"""Select financial-statement pages for CreditLens spreading."""

import re
from typing import Any, Dict, List, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 12000
MAX_RETRY_ATTEMPTS = 2

DecisionStatus = Literal[
    "RELEVANT",
    "NOT_RELEVANT",
    "REVIEW_REQUIRED",
]


class PageDecision(BaseModel):
    """Structured decision for one annual report page."""

    page_number: int = Field(
        description="Original physical PDF page number."
    )
    status: DecisionStatus = Field(
        description="Whether the page is relevant or needs manual review."
    )
    categories: List[str] = Field(
        default_factory=list,
        description=(
            "Categories such as income_statement, balance_sheet, "
            "cash_flow, changes_in_equity, notes, accounting_policies, "
            "auditor_report, or company_metadata."
        ),
    )
    matched_metrics: List[str] = Field(
        default_factory=list,
        description=(
            "Exact CreditLens template variable names supported by "
            "the page."
        ),
    )
    evidence: List[str] = Field(
        default_factory=list,
        description=(
            "Short exact text excerpts copied from the supplied page."
        ),
    )
    reason: str = Field(
        description="Explanation based on the supplied page content."
    )


class BatchPageSelectionDecision(BaseModel):
    """Structured decisions for a batch of annual report pages."""

    decisions: List[PageDecision] = Field(
        description="One decision for every supplied page."
    )


def _get_page_number(page_record: Dict[str, Any], index: int) -> int:
    """Return the original physical PDF page number."""

    page_number = page_record.get("page_number")

    if page_number is not None:
        try:
            return int(page_number)
        except (TypeError, ValueError):
            pass

    metadata = page_record.get("metadata") or {}

    if isinstance(metadata, dict):
        metadata_number = metadata.get("page_number")

        if metadata_number is not None:
            try:
                return int(metadata_number)
            except (TypeError, ValueError):
                pass

        metadata_page = metadata.get("page")

        if metadata_page is not None:
            try:
                return int(metadata_page) + 1
            except (TypeError, ValueError):
                pass

    return index + 1


def _get_page_record(page: Any) -> tuple[Dict[str, Any], str]:
    """Normalize a dictionary page or LangChain Document."""

    if isinstance(page, dict):
        page_record = dict(page)
        page_text = (
            page.get("text")
            or page.get("page_content")
            or page.get("content")
            or ""
        )
    else:
        metadata = getattr(page, "metadata", {}) or {}
        page_record = {"metadata": metadata}
        page_text = getattr(page, "page_content", "") or ""

    return page_record, str(page_text).strip()


def _build_template_context(
    excel_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Prepare CreditLens template metrics for the LLM."""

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


def _normalize_heading(value: str) -> str:
    """Normalize a line for section-heading comparisons."""

    value = value.lower()
    value = re.sub(r"[^a-z0-9 ]", " ", value)
    return " ".join(value.split())


def _get_heading_lines(page_text: str) -> List[str]:
    """Extract likely headings from the beginning of a page."""

    lines = [
        _normalize_heading(line)
        for line in page_text.splitlines()
        if line.strip()
    ]

    return lines[:15]


def _is_section_heading(
    heading_lines: List[str],
    expected_phrases: List[str],
) -> bool:
    """Check whether a page begins with a section heading."""

    for line in heading_lines:
        for phrase in expected_phrases:
            if line == phrase or line.startswith(f"{phrase} "):
                return True

    return False


def _detect_page_scope(
    page_text: str,
    current_scope: str,
) -> tuple[str, str]:
    """
    Detect consolidated or company-only report sections.

    The scope is carried forward until another section heading is found.
    """

    heading_lines = _get_heading_lines(page_text)

    company_headings = [
        "company financial statements",
        "parent company financial statements",
        "separate financial statements",
    ]

    consolidated_headings = [
        "consolidated financial statements",
        "group financial statements",
    ]

    if _is_section_heading(heading_lines, company_headings):
        return "company", "company_section_heading"

    if _is_section_heading(heading_lines, consolidated_headings):
        return "consolidated", "consolidated_section_heading"

    return current_scope, ""


def _is_structural_page(page_text: str) -> Optional[str]:
    """Identify pages that are not financial data pages."""

    heading_lines = _get_heading_lines(page_text)
    heading_text = " ".join(heading_lines[:8])

    if any(
        phrase in heading_text
        for phrase in (
            "table of contents",
            "contents",
            "financial statements contents",
        )
    ):
        return "Table of contents or navigation page."

    if _is_section_heading(
        heading_lines,
        [
            "consolidated financial statements",
            "company financial statements",
            "parent company financial statements",
        ],
    ):
        return "Financial statements section divider."

    return None


def _prepare_pages(
    pdf_pages: List[Any],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Normalize pages and determine their financial-statement scope."""

    prepared_pages = []
    decisions = []
    errors = []
    current_scope = "unknown"
    seen_page_numbers = set()

    for index, page in enumerate(pdf_pages):
        page_record, full_text = _get_page_record(page)
        page_number = _get_page_number(page_record, index)

        if page_number in seen_page_numbers:
            errors.append(
                f"Duplicate physical PDF page number: {page_number}."
            )
            decisions.append({
                "page_number": page_number,
                "status": "REVIEW_REQUIRED",
                "categories": [],
                "matched_metrics": [],
                "evidence": [],
                "reason": "Duplicate page number detected.",
            })
            continue

        seen_page_numbers.add(page_number)

        if not full_text:
            decisions.append({
                "page_number": page_number,
                "status": "REVIEW_REQUIRED",
                "categories": [],
                "matched_metrics": [],
                "evidence": [],
                "reason": "No extracted text is available for this page.",
            })
            errors.append(
                f"Page {page_number}: No text available for evaluation."
            )
            continue

        current_scope, scope_anchor = _detect_page_scope(
            full_text,
            current_scope,
        )

        page_record.update({
            "page_number": page_number,
            "text": full_text,
            "page_content": full_text,
            "financial_section_scope": current_scope,
            "section_anchor": scope_anchor,
        })

        structural_reason = _is_structural_page(full_text)

        if current_scope == "company":
            decisions.append({
                "page_number": page_number,
                "status": "NOT_RELEVANT",
                "categories": ["company_financial_statements"],
                "matched_metrics": [],
                "evidence": [],
                "reason": (
                    "Excluded because the page belongs to the "
                    "company-only financial statements section."
                ),
            })
            continue

        if structural_reason:
            decisions.append({
                "page_number": page_number,
                "status": "NOT_RELEVANT",
                "categories": ["document_structure"],
                "matched_metrics": [],
                "evidence": [],
                "reason": structural_reason,
            })
            continue

        prepared_pages.append({
            "page_number": page_number,
            "text": full_text,
            "page_record": page_record,
            "scope": current_scope,
        })

    return prepared_pages, decisions, errors


def _build_page_context(
    pages: List[Dict[str, Any]],
    index: int,
) -> str:
    """Build context from the current page and adjacent pages."""

    context_parts = []

    for neighbor_index in (index - 1, index + 1):
        if 0 <= neighbor_index < len(pages):
            neighbor = pages[neighbor_index]
            neighbor_text = neighbor["text"][:1200]

            context_parts.append(
                f"Adjacent page {neighbor['page_number']}:\n"
                f"{neighbor_text}"
            )

    if not context_parts:
        return "No adjacent page context is available."

    return "\n\n".join(context_parts)


def _build_messages(
    batch_content: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
) -> List[Any]:
    """Build the structured-output prompt."""

    system_prompt = """
You are an expert financial document analyst supporting CreditLens
financial spreading.

Determine whether each supplied annual report page contains information
needed to populate or interpret the supplied CreditLens template.

Scope rules:
- Prioritize consolidated financial statements and their notes.
- Do not select company-only or parent-company-only financial statements
  when the supplied page scope is company.
- A page marked consolidated belongs to the consolidated reporting scope.
- A page marked unknown must be evaluated using its actual content.
- Do not treat a table of contents or section divider as financial data.

Relevance rules:
- Consider income statements, balance sheets, cash flow statements,
  changes in equity, financial statement notes, and relevant accounting
  policies.
- Notes can be relevant when they explain or break down a CreditLens
  metric, even if they do not contain a primary statement.
- Continuation pages can be relevant when their content supports a
  CreditLens metric.
- Do not select a page merely because it contains financial terminology.
- Do not infer financial values or evidence that is not present.

Evidence rules:
- For RELEVANT, provide at least one exact excerpt copied from the
  current page.
- For RELEVANT, provide at least one exact CreditLens variable name
  from the supplied template metrics.
- Do not use a metric merely because it is broadly related to the page.
- If relevance is plausible but the evidence or metric mapping is unclear,
  return REVIEW_REQUIRED.
- Use NOT_RELEVANT when the page does not support the template.

Return exactly one decision for every supplied page.
Preserve the physical PDF page number.
"""

    pages_text = []

    for item in batch_content:
        pages_text.append(
            f"""
PDF PAGE NUMBER: {item["page_number"]}
SECTION SCOPE: {item["scope"]}

CURRENT PAGE CONTENT:
{item["text"]}

NEIGHBORING PAGE CONTEXT:
{item["neighbor_context"]}
"""
        )

    human_prompt = f"""
CreditLens template metrics:
{template_metrics}

Evaluate these pages independently:

{"".join(pages_text)}
"""

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def _validate_decision(
    decision: PageDecision,
    page_text: str,
    valid_metrics: set,
) -> PageDecision:
    """Validate the LLM evidence and template-variable references."""

    if decision.status != "RELEVANT":
        return decision

    valid_evidence = [
        evidence
        for evidence in decision.evidence
        if evidence.strip() and evidence in page_text
    ]

    valid_matched_metrics = [
        metric
        for metric in decision.matched_metrics
        if metric in valid_metrics
    ]

    decision.evidence = valid_evidence
    decision.matched_metrics = valid_matched_metrics

    if not valid_evidence or not valid_matched_metrics:
        decision.status = "REVIEW_REQUIRED"
        decision.reason = (
            "The page did not provide both verifiable text evidence "
            "and an exact CreditLens template variable match. "
            f"Original assessment: {decision.reason}"
        )

    return decision


def _invoke_single_page(
    structured_llm: Any,
    item: Dict[str, Any],
    template_metrics: List[Dict[str, Any]],
    valid_metrics: set,
) -> PageDecision:
    """Retry an individual page when its batch decision is missing."""

    single_page = dict(item)
    single_page["neighbor_context"] = item["neighbor_context"]

    response = structured_llm.invoke(
        _build_messages([single_page], template_metrics)
    )

    if not response.decisions:
        raise ValueError("The LLM returned no decision.")

    decision = response.decisions[0]

    if decision.page_number != item["page_number"]:
        raise ValueError(
            f"Expected page {item['page_number']}, "
            f"received page {decision.page_number}."
        )

    return _validate_decision(
        decision,
        item["text"],
        valid_metrics,
    )


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Select consolidated financial pages using an LLM."""

    llm = state.get("llm")
    pdf_pages = state.get("pdf_pages", []) or []
    excel_data = state.get("excel_data", []) or []
    errors = list(state.get("errors", []) or [])

    if llm is None:
        return {
            "selected_pages": [],
            "review_pages": [],
            "llm_page_decisions": [],
            "errors": errors + [
                "LLM is not available. Run connect_llm first."
            ],
        }

    if not pdf_pages:
        return {
            "selected_pages": [],
            "review_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No parsed PDF pages were provided."],
        }

    template_metrics = _build_template_context(excel_data)

    if not template_metrics:
        return {
            "selected_pages": [],
            "review_pages": [],
            "llm_page_decisions": [],
            "errors": errors + [
                "No usable CreditLens template metrics were provided."
            ],
        }

    valid_metrics = {
        metric["variable"]
        for metric in template_metrics
    }

    prepared_pages, page_decisions, preparation_errors = _prepare_pages(
        pdf_pages
    )
    errors.extend(preparation_errors)

    structured_llm = llm.with_structured_output(
        BatchPageSelectionDecision
    )

    for index, item in enumerate(prepared_pages):
        item["neighbor_context"] = _build_page_context(
            prepared_pages,
            index,
        )

    for start in range(0, len(prepared_pages), BATCH_SIZE):
        batch = prepared_pages[start:start + BATCH_SIZE]
        batch_decisions = {}

        try:
            response = structured_llm.invoke(
                _build_messages(batch, template_metrics)
            )

            for decision in response.decisions:
                if decision.page_number in batch_decisions:
                    errors.append(
                        f"Duplicate LLM decision for page "
                        f"{decision.page_number}."
                    )
                    continue

                batch_decisions[decision.page_number] = decision

        except Exception as exc:
            errors.append(
                f"Batch starting at page {batch[0]['page_number']} "
                f"failed: {exc}"
            )

        for item in batch:
            page_number = item["page_number"]
            decision = batch_decisions.get(page_number)

            if decision is None:
                retry_error = None

                for attempt in range(MAX_RETRY_ATTEMPTS):
                    try:
                        decision = _invoke_single_page(
                            structured_llm,
                            item,
                            template_metrics,
                            valid_metrics,
                        )
                        break
                    except Exception as exc:
                        retry_error = exc

                if decision is None:
                    decision = PageDecision(
                        page_number=page_number,
                        status="REVIEW_REQUIRED",
                        reason=(
                            "The page could not be evaluated after "
                            f"{MAX_RETRY_ATTEMPTS} retries: {retry_error}"
                        ),
                    )
            else:
                decision = _validate_decision(
                    decision,
                    item["text"],
                    valid_metrics,
                )

            page_record = item["page_record"]
            decision_data = decision.model_dump()

            page_record.update({
                "llm_status": decision.status,
                "llm_categories": decision.categories,
                "llm_matched_metrics": decision.matched_metrics,
                "llm_evidence": decision.evidence,
                "llm_selection_reason": decision.reason,
            })

            decision_data["financial_section_scope"] = item["scope"]
            page_decisions.append(decision_data)

            if decision.status == "RELEVANT":
                page_record["llm_selected"] = True
            elif decision.status == "REVIEW_REQUIRED":
                page_record["llm_selected"] = False

    selected_pages = []
    review_pages = []

    decision_by_page = {
        decision["page_number"]: decision
        for decision in page_decisions
    }

    for item in prepared_pages:
        page_number = item["page_number"]
        decision = decision_by_page.get(page_number)

        if not decision:
            continue

        if decision["status"] == "RELEVANT":
            selected_pages.append(item["page_record"])
        elif decision["status"] == "REVIEW_REQUIRED":
            review_pages.append(item["page_record"])

    page_decisions.sort(key=lambda item: item["page_number"])
    selected_pages.sort(key=lambda item: item["page_number"])
    review_pages.sort(key=lambda item: item["page_number"])

    print("Total PDF pages:", len(pdf_pages))
    print("Pages with LLM evaluation:", len(prepared_pages))
    print("Total page decisions:", len(page_decisions))
    print("Selected pages:", len(selected_pages))
    print("Pages requiring review:", len(review_pages))
    print(
        "Selected page numbers:",
        [page["page_number"] for page in selected_pages],
    )
    print(
        "Review page numbers:",
        [page["page_number"] for page in review_pages],
    )

    return {
        "selected_pages": selected_pages,
        "review_pages": review_pages,
        "llm_page_decisions": page_decisions,
        "errors": errors,
    }
```
