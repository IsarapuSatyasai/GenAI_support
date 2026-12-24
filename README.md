### SELECT_PAGE_LLM
```python
"""Select relevant annual report pages using an LLM."""

from typing import Any, Dict, List, Literal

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
        description=(
            "RELEVANT, NOT_RELEVANT, or REVIEW_REQUIRED."
        )
    )
    categories: List[str] = Field(
        default_factory=list,
        description=(
            "Categories such as income_statement, balance_sheet, "
            "cash_flow, changes_in_equity, notes, accounting_policies."
        ),
    )
    matched_metrics: List[str] = Field(
        default_factory=list,
        description=(
            "Exact CreditLens template variable names supported "
            "by the page."
        ),
    )
    evidence: List[str] = Field(
        default_factory=list,
        description=(
            "Short exact phrases or table headings copied from "
            "the supplied page that support the decision."
        ),
    )
    reason: str = Field(
        description="Explanation based on the actual page content."
    )


class BatchPageSelectionDecision(BaseModel):
    """Structured decisions for a batch of PDF pages."""

    decisions: List[PageDecision] = Field(
        description="One decision for every supplied PDF page."
    )


def _get_page_number(
    page_record: Dict[str, Any],
    index: int,
) -> int:
    """Get the original physical PDF page number."""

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
    """Normalize a LangChain Document or dictionary page."""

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


def _build_messages(
    batch_content: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
) -> List[Any]:
    """Build the LLM prompt for a batch of PDF pages."""

    system_prompt = """
You are an expert financial document analyst supporting
CreditLens financial spreading.

Your task is to classify every supplied annual report PDF page
using the CreditLens template metrics and the actual page content.

Use exactly one of these statuses:

1. RELEVANT
Select a page when it contains information that directly supports
a CreditLens financial spreading variable or provides necessary
context for interpreting that financial information.

Examples:
- Consolidated income statement.
- Consolidated balance sheet.
- Consolidated cash flow statement.
- Consolidated statement of changes in equity.
- Notes supporting financial statement figures.
- Accounting policies relevant to reported financial figures.
- Explanations of revenue, expenses, taxes, debt, cash, receivables,
  payables, leases, assets, liabilities, equity, and financial risks.
- Continuation pages containing relevant financial disclosures.

2. NOT_RELEVANT
Select this status when the page does not support the CreditLens
financial spreading requirements.

Examples:
- Marketing and general business descriptions.
- Generic sustainability or governance information unrelated
  to the financial spreading variables.
- Generic management commentary without relevant financial data.
- Parent-company-only financial statements when consolidated
  statements are the required reporting scope.
- Unrelated appendices and decorative divider pages.

3. REVIEW_REQUIRED
Use this status when the page may be relevant but the evidence,
reporting scope, or relationship to a CreditLens variable is unclear.

Important rules:
- Consolidated financial statements are the primary reporting scope.
- Never mix parent-company-only figures with consolidated figures.
- Supporting notes and relevant accounting policies may be relevant.
- A continuation page may be relevant even without a repeated heading.
- Evaluate each page independently.
- Do not select pages merely because they contain financial terms.
- Do not invent figures, headings, evidence, or template variables.
- matched_metrics must use exact variable names from the template.
- evidence must contain short exact phrases copied from the page.
- If there is no direct supporting evidence, do not classify the
  page as RELEVANT.
- Return exactly one decision for every supplied page.
- Preserve the original physical PDF page number.
"""

    pages_text = "\n\n".join(
        (
            f"PDF PAGE NUMBER: {item['page_number']}\n"
            f"PAGE CONTENT:\n{item['text']}"
        )
        for item in batch_content
    )

    human_prompt = f"""
CreditLens template metrics:

{template_metrics}

Evaluate these PDF pages independently:

{pages_text}
"""

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def _invoke_batch(
    structured_llm: Any,
    batch_content: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
) -> List[PageDecision]:
    """Invoke the LLM and return its page decisions."""

    response = structured_llm.invoke(
        _build_messages(batch_content, template_metrics)
    )

    return response.decisions


def _validate_decision(
    decision: PageDecision,
    page_text: str,
    valid_metrics: set,
) -> tuple[PageDecision, str]:
    """Validate evidence and matched template metrics."""

    page_text_lower = page_text.lower()

    valid_evidence = [
        evidence
        for evidence in decision.evidence
        if evidence.strip().lower() in page_text_lower
    ]

    valid_matched_metrics = [
        metric
        for metric in decision.matched_metrics
        if metric in valid_metrics
    ]

    decision.evidence = valid_evidence
    decision.matched_metrics = valid_matched_metrics

    if decision.status == "RELEVANT":
        if not valid_evidence:
            decision.status = "REVIEW_REQUIRED"
            return decision, (
                "The LLM did not provide verifiable page evidence."
            )

        if not valid_matched_metrics and not decision.categories:
            decision.status = "REVIEW_REQUIRED"
            return decision, (
                "No CreditLens metric or financial category was matched."
            )

    return decision, ""


def _make_review_decision(
    page_number: int,
    reason: str,
) -> PageDecision:
    """Create a review decision when the LLM cannot classify a page."""

    return PageDecision(
        page_number=page_number,
        status="REVIEW_REQUIRED",
        reason=reason,
    )


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Select relevant PDF pages using structured LLM decisions."""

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
            "errors": errors + [
                "No parsed PDF pages were provided."
            ],
        }

    if not excel_data:
        return {
            "selected_pages": [],
            "review_pages": [],
            "llm_page_decisions": [],
            "errors": errors + [
                "No CreditLens template metrics were provided."
            ],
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
        metric["variable"] for metric in template_metrics
    }

    structured_llm = llm.with_structured_output(
        BatchPageSelectionDecision
    )

    page_items = []
    input_page_numbers = set()

    for index, page in enumerate(pdf_pages):
        page_record, full_text = _get_page_record(page)
        page_number = _get_page_number(page_record, index)

        if page_number in input_page_numbers:
            errors.append(
                f"Duplicate input PDF page number: {page_number}."
            )
            continue

        input_page_numbers.add(page_number)

        if not full_text:
            errors.append(
                f"Page {page_number}: No text available for evaluation."
            )
            continue

        page_items.append({
            "page_number": page_number,
            "text": full_text[:MAX_PAGE_CHARACTERS],
            "full_text": full_text,
            "page_record": page_record,
        })

    decision_map: Dict[int, PageDecision] = {}

    for start in range(0, len(page_items), BATCH_SIZE):
        batch_content = page_items[start:start + BATCH_SIZE]
        expected_numbers = {
            item["page_number"] for item in batch_content
        }

        retry_numbers = set()

        try:
            decisions = _invoke_batch(
                structured_llm,
                batch_content,
                template_metrics,
            )

            decisions_by_number: Dict[int, List[PageDecision]] = {}

            for decision in decisions:
                decisions_by_number.setdefault(
                    decision.page_number, []
                ).append(decision)

            for page_number in expected_numbers:
                returned = decisions_by_number.get(page_number, [])

                if len(returned) != 1:
                    retry_numbers.add(page_number)

                    if len(returned) > 1:
                        errors.append(
                            f"Duplicate LLM decisions for page "
                            f"{page_number}; retrying individually."
                        )
                    else:
                        errors.append(
                            f"Missing LLM decision for page "
                            f"{page_number}; retrying individually."
                        )
                    continue

                decision_map[page_number] = returned[0]

            unexpected = (
                set(decisions_by_number) - expected_numbers
            )

            if unexpected:
                errors.append(
                    f"Unexpected page numbers returned by LLM: "
                    f"{sorted(unexpected)}."
                )

        except Exception as exc:
            retry_numbers.update(expected_numbers)
            errors.append(
                f"Batch starting at page "
                f"{batch_content[0]['page_number']} failed: {exc}"
            )

        batch_lookup = {
            item["page_number"]: item
            for item in batch_content
        }

        for page_number in sorted(retry_numbers):
            item = batch_lookup[page_number]
            retry_succeeded = False

            for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
                try:
                    retry_decisions = _invoke_batch(
                        structured_llm,
                        [item],
                        template_metrics,
                    )

                    matching = [
                        decision
                        for decision in retry_decisions
                        if decision.page_number == page_number
                    ]

                    if len(matching) != 1:
                        raise ValueError(
                            "Retry did not return exactly one "
                            "matching page decision."
                        )

                    decision_map[page_number] = matching[0]
                    retry_succeeded = True
                    break

                except Exception as exc:
                    errors.append(
                        f"Retry {attempt} failed for page "
                        f"{page_number}: {exc}"
                    )

            if not retry_succeeded:
                decision_map[page_number] = _make_review_decision(
                    page_number,
                    "Automatic classification failed. Manual review required.",
                )

    selected_pages = []
    review_pages = []
    page_decisions = []

    item_lookup = {
        item["page_number"]: item
        for item in page_items
    }

    for page_number in sorted(item_lookup):
        item = item_lookup[page_number]
        decision = decision_map.get(page_number)

        if decision is None:
            decision = _make_review_decision(
                page_number,
                "No valid LLM decision was available.",
            )

        decision, validation_error = _validate_decision(
            decision,
            item["full_text"],
            valid_metrics,
        )

        if validation_error:
            errors.append(
                f"Page {page_number}: {validation_error}"
            )

        page_record = item["page_record"]
        decision_data = decision.model_dump()

        page_record.update({
            "page_number": page_number,
            "text": item["full_text"],
            "page_content": item["full_text"],
            "llm_status": decision.status,
            "llm_selected": decision.status == "RELEVANT",
            "llm_categories": decision.categories,
            "llm_matched_metrics": decision.matched_metrics,
            "llm_evidence": decision.evidence,
            "llm_selection_reason": decision.reason,
        })

        page_decisions.append(decision_data)

        if decision.status == "RELEVANT":
            selected_pages.append(page_record)
        elif decision.status == "REVIEW_REQUIRED":
            review_pages.append(page_record)

    expected_page_numbers = {
        item["page_number"] for item in page_items
    }
    evaluated_page_numbers = {
        decision["page_number"] for decision in page_decisions
    }

    missing_final = expected_page_numbers - evaluated_page_numbers

    if missing_final:
        errors.append(
            f"Pages without final decisions: {sorted(missing_final)}."
        )

    print("Total PDF pages:", len(pdf_pages))
    print("Pages evaluated:", len(page_decisions))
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
