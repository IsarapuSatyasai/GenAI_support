### SELECT_PAGE_LLM
```python

"""Select annual report pages for a fixed CreditLens template."""

import json
import re
from typing import Any, Dict, List, Literal, Set

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


BATCH_SIZE = 8
MAX_PAGE_CHARACTERS = 12000
MAX_CONTEXT_CHARACTERS = 1000
MAX_RETRY_ATTEMPTS = 2

DecisionStatus = Literal[
    "RELEVANT",
    "NOT_RELEVANT",
    "REVIEW_REQUIRED",
]

ReportingScope = Literal[
    "consolidated",
    "parent_company",
    "standalone",
    "subsidiary",
    "segment",
    "other",
    "unknown",
]

PageType = Literal[
    "income_statement",
    "balance_sheet",
    "cash_flow",
    "changes_in_equity",
    "financial_note",
    "accounting_policy",
    "auditor_report",
    "company_information",
    "management_commentary",
    "table_of_contents",
    "section_divider",
    "other",
]


class StructureDecision(BaseModel):
    """Document structure classification for one page."""

    page_number: int
    reporting_scope: ReportingScope
    page_type: PageType
    section_label: str = Field(
        description="Short description of the section this page belongs to."
    )
    reason: str


class BatchStructureDecision(BaseModel):
    """Document structure decisions for a batch."""

    decisions: List[StructureDecision]


class MetricMapping(BaseModel):
    """Evidence connecting a page to a CreditLens variable."""

    variable: str
    relationship: Literal[
        "direct_value",
        "breakdown",
        "reconciliation",
        "explanatory_note",
        "accounting_policy",
    ]
    evidence: str


class PageDecision(BaseModel):
    """Financial relevance decision for one page."""

    page_number: int
    status: DecisionStatus
    confidence: float = Field(ge=0, le=1)
    matched_metrics: List[MetricMapping] = Field(default_factory=list)
    reason: str


class BatchPageSelectionDecision(BaseModel):
    """Financial relevance decisions for a batch."""

    decisions: List[PageDecision]


def _get_page_number(
    page_record: Dict[str, Any],
    index: int,
) -> int:
    """Return the physical PDF page number."""

    page_number = page_record.get("page_number")

    if page_number is not None:
        try:
            return int(page_number)
        except (TypeError, ValueError):
            pass

    metadata = page_record.get("metadata") or {}

    if isinstance(metadata, dict):
        for key in ("page_number", "page"):
            value = metadata.get(key)

            if value is None:
                continue

            try:
                number = int(value)
                return number + 1 if key == "page" else number
            except (TypeError, ValueError):
                continue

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


def _normalize_text(value: str) -> str:
    """Normalize text for evidence matching."""

    return re.sub(r"\s+", " ", value).strip().casefold()


def _build_template_context(
    excel_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Prepare the fixed CreditLens template metrics."""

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


def _prepare_pages(
    pdf_pages: List[Any],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Normalize pages and identify pages that cannot be evaluated."""

    prepared_pages = []
    initial_decisions = []
    errors = []
    seen_pages: Set[int] = set()

    for index, page in enumerate(pdf_pages):
        page_record, full_text = _get_page_record(page)
        page_number = _get_page_number(page_record, index)

        if page_number in seen_pages:
            errors.append(
                f"Duplicate physical PDF page number: {page_number}."
            )
            initial_decisions.append({
                "page_number": page_number,
                "status": "REVIEW_REQUIRED",
                "reporting_scope": "unknown",
                "page_type": "other",
                "section_label": "",
                "matched_metrics": [],
                "reason": "Duplicate physical PDF page number.",
            })
            continue

        seen_pages.add(page_number)

        if not full_text:
            errors.append(
                f"Page {page_number}: No extracted text available."
            )
            initial_decisions.append({
                "page_number": page_number,
                "status": "REVIEW_REQUIRED",
                "reporting_scope": "unknown",
                "page_type": "other",
                "section_label": "",
                "matched_metrics": [],
                "reason": "No extracted text is available.",
            })
            continue

        page_record.update({
            "page_number": page_number,
            "text": full_text,
            "page_content": full_text,
        })

        prepared_pages.append({
            "page_number": page_number,
            "text": full_text,
            "page_record": page_record,
        })

    return prepared_pages, initial_decisions, errors


def _build_neighbor_context(
    pages: List[Dict[str, Any]],
    index: int,
) -> str:
    """Return limited context from adjacent physical pages."""

    context = []

    for neighbor_index in (index - 1, index + 1):
        if 0 <= neighbor_index < len(pages):
            neighbor = pages[neighbor_index]
            context.append({
                "page_number": neighbor["page_number"],
                "text": neighbor["text"][:MAX_CONTEXT_CHARACTERS],
            })

    return json.dumps(context, ensure_ascii=False)


def _build_structure_messages(
    batch: List[Dict[str, Any]],
) -> List[Any]:
    """Build a report-independent document structure prompt."""

    system_prompt = """
You are an expert annual report structure analyst.

Identify the reporting scope and document section of every supplied
physical PDF page.

The report is unknown. Do not assume a company, industry, country,
accounting standard, terminology, page order, or document structure.

Use the actual page content and neighboring-page context.

Identify the reporting entity represented by the page:
- consolidated: group or consolidated reporting entity
- parent_company: parent entity's own financial statements
- standalone: an individual entity's financial statements
- subsidiary: a subsidiary entity's financial statements
- segment: a business or geographical segment
- other: another identifiable reporting scope
- unknown: insufficient evidence to determine scope

Identify the page type from its content.

A financial note should be identified as a financial_note even when
it contains no primary statement.

Use section_label to describe the section in natural language.
Keep the label consistent for pages that clearly belong to the same
section. Do not invent section boundaries.

Do not infer reporting scope from physical page numbers.

If the page is a continuation page, use neighboring-page context.
If scope cannot be determined reliably, return unknown.

Return exactly one decision for every supplied page.
Preserve the original physical PDF page number.
"""

    pages_text = [
        {
            "page_number": item["page_number"],
            "content": item["text"][:MAX_PAGE_CHARACTERS],
            "neighboring_pages": item["neighbor_context"],
        }
        for item in batch
    ]

    human_prompt = (
        "Classify the following annual report pages:\n"
        + json.dumps(pages_text, ensure_ascii=False)
    )

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def _build_selection_messages(
    batch: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
    expected_scope: str,
) -> List[Any]:
    """Build the strict CreditLens relevance prompt."""

    system_prompt = """
You are an expert financial analyst performing CreditLens page selection.

The supplied CreditLens template is fixed.
The annual report is unknown and may use different terminology,
accounting standards, layouts, and section structures.

Evaluate each page against the actual template variables and the
provided document structure information.

A page is RELEVANT only if:
1. It belongs to the expected reporting scope.
2. It supports at least one supplied CreditLens template variable.
3. Its evidence has a clear financial relationship to that variable.

Accept these relationships:
- direct_value: contains the financial value.
- breakdown: provides a component or breakdown of the value.
- reconciliation: explains movements or reconciles balances.
- explanatory_note: explains a relevant financial amount.
- accounting_policy: explains a policy necessary to interpret a
  relevant template variable.

Do not select a page only because it contains financial terminology,
general company information, operational information, or risk language.

A page containing generic accounting policies is not automatically
relevant. The policy must support a supplied template variable.

A table of contents, section divider, generic company profile,
management commentary, or unrelated narrative is not relevant unless
its actual content directly supports a supplied template variable.

Do not map a page to a variable based on the variable name alone.
The page evidence must support the meaning of the variable.

Use exact variable names from the supplied template.
For each mapping, provide an exact excerpt from the current page.
Do not use neighboring pages as evidence.

If the page appears relevant but its mapping or reporting scope is
ambiguous, return REVIEW_REQUIRED.

If no template variable is supported, return NOT_RELEVANT.

Return exactly one decision for every supplied page.
Preserve the physical PDF page number.
"""

    page_data = []

    for item in batch:
        page_data.append({
            "page_number": item["page_number"],
            "reporting_scope": item["reporting_scope"],
            "page_type": item["page_type"],
            "section_label": item["section_label"],
            "page_content": item["text"][:MAX_PAGE_CHARACTERS],
            "neighboring_pages": item["neighbor_context"],
        })

    human_prompt = f"""
EXPECTED REPORTING SCOPE:
{expected_scope}

CREDITLENS TEMPLATE:
{json.dumps(template_metrics, ensure_ascii=False, default=str)}

PAGES:
{json.dumps(page_data, ensure_ascii=False)}
"""

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def _validate_decision(
    decision: PageDecision,
    page_text: str,
    valid_metrics: Set[str],
    expected_scope: str,
    detected_scope: str,
) -> PageDecision:
    """Validate metric names, evidence, and reporting scope."""

    normalized_page_text = _normalize_text(page_text)
    validated_mappings = []

    for mapping in decision.matched_metrics:
        variable = mapping.variable.strip()
        evidence = mapping.evidence.strip()

        if variable not in valid_metrics:
            continue

        if not evidence:
            continue

        if _normalize_text(evidence) not in normalized_page_text:
            continue

        validated_mappings.append(mapping)

    decision.matched_metrics = validated_mappings

    if expected_scope != "unspecified":
        if detected_scope == "unknown":
            decision.status = "REVIEW_REQUIRED"
            decision.reason = (
                "Reporting scope could not be established reliably."
            )
            return decision

        if detected_scope != expected_scope:
            decision.status = "NOT_RELEVANT"
            decision.matched_metrics = []
            decision.reason = (
                "Page reporting scope does not match the required "
                "CreditLens reporting scope."
            )
            return decision

    if decision.status == "RELEVANT" and not validated_mappings:
        decision.status = "REVIEW_REQUIRED"
        decision.reason = (
            "No valid template variable mapping with verifiable "
            "evidence was returned."
        )

    if (
        decision.status == "RELEVANT"
        and decision.confidence < 0.80
    ):
        decision.status = "REVIEW_REQUIRED"
        decision.reason = (
            "The model confidence is below the configured "
            "selection threshold. "
            f"Original assessment: {decision.reason}"
        )

    return decision


def _invoke_structure_batch(
    structured_llm: Any,
    batch: List[Dict[str, Any]],
) -> Dict[int, StructureDecision]:
    """Classify document structure for one batch."""

    response = structured_llm.invoke(
        _build_structure_messages(batch)
    )

    expected = {
        item["page_number"] for item in batch
    }
    results = {}

    for decision in response.decisions:
        if decision.page_number not in expected:
            continue

        if decision.page_number in results:
            continue

        results[decision.page_number] = decision

    return results


def _invoke_selection_batch(
    structured_llm: Any,
    batch: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
    expected_scope: str,
) -> Dict[int, PageDecision]:
    """Classify financial relevance for one batch."""

    response = structured_llm.invoke(
        _build_selection_messages(
            batch,
            template_metrics,
            expected_scope,
        )
    )

    expected = {
        item["page_number"] for item in batch
    }
    results = {}

    for decision in response.decisions:
        if decision.page_number not in expected:
            continue

        if decision.page_number in results:
            continue

        results[decision.page_number] = decision

    return results


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Select annual report pages for the CreditLens template."""

    llm = state.get("llm")
    pdf_pages = state.get("pdf_pages", []) or []
    excel_data = state.get("excel_data", []) or []
    errors = list(state.get("errors", []) or [])

    expected_scope = str(
        state.get("expected_reporting_scope") or "consolidated"
    ).strip().lower()

    allowed_scopes = {
        "consolidated",
        "parent_company",
        "standalone",
        "subsidiary",
        "segment",
        "other",
        "unspecified",
    }

    if expected_scope not in allowed_scopes:
        errors.append(
            f"Unsupported reporting scope '{expected_scope}'. "
            "Using consolidated scope."
        )
        expected_scope = "consolidated"

    if llm is None:
        return {
            "selected_pages": [],
            "review_pages": [],
            "excluded_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["LLM is not available."],
        }

    if not pdf_pages:
        return {
            "selected_pages": [],
            "review_pages": [],
            "excluded_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No parsed PDF pages were provided."],
        }

    template_metrics = _build_template_context(excel_data)

    if not template_metrics:
        return {
            "selected_pages": [],
            "review_pages": [],
            "excluded_pages": [],
            "llm_page_decisions": [],
            "errors": errors + [
                "No usable CreditLens template metrics were provided."
            ],
        }

    valid_metrics = {
        metric["variable"] for metric in template_metrics
    }

    pages, initial_decisions, preparation_errors = _prepare_pages(
        pdf_pages
    )
    errors.extend(preparation_errors)

    for index, item in enumerate(pages):
        item["neighbor_context"] = _build_neighbor_context(
            pages,
            index,
        )

    structure_llm = llm.with_structured_output(
        BatchStructureDecision
    )
    selection_llm = llm.with_structured_output(
        BatchPageSelectionDecision
    )

    structure_by_page = {}

    for start in range(0, len(pages), BATCH_SIZE):
        batch = pages[start:start + BATCH_SIZE]
        results = {}

        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                results = _invoke_structure_batch(
                    structure_llm,
                    batch,
                )
                break
            except Exception as exc:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    errors.append(
                        f"Structure batch at page "
                        f"{batch[0]['page_number']} failed: {exc}"
                    )

        for item in batch:
            page_number = item["page_number"]
            structure = results.get(page_number)

            if structure is None:
                structure_by_page[page_number] = None
                continue

            structure_by_page[page_number] = structure

            item["reporting_scope"] = structure.reporting_scope
            item["page_type"] = structure.page_type
            item["section_label"] = structure.section_label

    page_decisions = list(initial_decisions)

    eligible_pages = []

    for item in pages:
        page_number = item["page_number"]
        structure = structure_by_page.get(page_number)

        if structure is None:
            page_decisions.append({
                "page_number": page_number,
                "status": "REVIEW_REQUIRED",
                "reporting_scope": "unknown",
                "page_type": "other",
                "section_label": "",
                "matched_metrics": [],
                "confidence": 0.0,
                "reason": "Document structure classification failed.",
            })
            continue

        item["reporting_scope"] = structure.reporting_scope
        item["page_type"] = structure.page_type
        item["section_label"] = structure.section_label

        if structure.page_type in {
            "table_of_contents",
            "section_divider",
        }:
            page_decisions.append({
                "page_number": page_number,
                "status": "NOT_RELEVANT",
                "reporting_scope": structure.reporting_scope,
                "page_type": structure.page_type,
                "section_label": structure.section_label,
                "matched_metrics": [],
                "confidence": 1.0,
                "reason": "Structural page without financial data.",
            })
            continue

        if expected_scope != "unspecified":
            if structure.reporting_scope == "unknown":
                page_decisions.append({
                    "page_number": page_number,
                    "status": "REVIEW_REQUIRED",
                    "reporting_scope": "unknown",
                    "page_type": structure.page_type,
                    "section_label": structure.section_label,
                    "matched_metrics": [],
                    "confidence": 0.0,
                    "reason": "Reporting scope could not be identified.",
                })
                continue

            if structure.reporting_scope != expected_scope:
                page_decisions.append({
                    "page_number": page_number,
                    "status": "NOT_RELEVANT",
                    "reporting_scope": structure.reporting_scope,
                    "page_type": structure.page_type,
                    "section_label": structure.section_label,
                    "matched_metrics": [],
                    "confidence": 1.0,
                    "reason": (
                        "Page belongs to a reporting scope outside "
                        "the required CreditLens scope."
                    ),
                })
                continue

        eligible_pages.append(item)

    for start in range(0, len(eligible_pages), BATCH_SIZE):
        batch = eligible_pages[start:start + BATCH_SIZE]
        results = {}

        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                results = _invoke_selection_batch(
                    selection_llm,
                    batch,
                    template_metrics,
                    expected_scope,
                )
                break
            except Exception as exc:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    errors.append(
                        f"Selection batch at page "
                        f"{batch[0]['page_number']} failed: {exc}"
                    )

        for item in batch:
            page_number = item["page_number"]
            decision = results.get(page_number)

            if decision is None:
                retry_error = None

                for _ in range(MAX_RETRY_ATTEMPTS):
                    try:
                        results_single = _invoke_selection_batch(
                            selection_llm,
                            [item],
                            template_metrics,
                            expected_scope,
                        )
                        decision = results_single.get(page_number)

                        if decision is not None:
                            break
                    except Exception as exc:
                        retry_error = exc

                if decision is None:
                    decision = PageDecision(
                        page_number=page_number,
                        status="REVIEW_REQUIRED",
                        confidence=0.0,
                        matched_metrics=[],
                        reason=(
                            "Page classification failed after retries: "
                            f"{retry_error}"
                        ),
                    )

            decision = _validate_decision(
                decision,
                item["text"],
                valid_metrics,
                expected_scope,
                item["reporting_scope"],
            )

            decision_data = decision.model_dump()
            decision_data.update({
                "reporting_scope": item["reporting_scope"],
                "page_type": item["page_type"],
                "section_label": item["section_label"],
            })
            page_decisions.append(decision_data)

            item["page_record"].update({
                "llm_status": decision.status,
                "llm_confidence": decision.confidence,
                "llm_reporting_scope": item["reporting_scope"],
                "llm_page_type": item["page_type"],
                "llm_section_label": item["section_label"],
                "llm_matched_metrics": [
                    mapping.model_dump()
                    for mapping in decision.matched_metrics
                ],
                "llm_selection_reason": decision.reason,
            })

    decisions_by_page = {
        decision["page_number"]: decision
        for decision in page_decisions
    }

    page_records = {
        item["page_number"]: item["page_record"]
        for item in pages
    }

    selected_pages = []
    review_pages = []
    excluded_pages = []

    for decision in page_decisions:
        page_number = decision["page_number"]
        page_record = page_records.get(
            page_number,
            {"page_number": page_number},
        )

        if decision["status"] == "RELEVANT":
            selected_pages.append(page_record)
        elif decision["status"] == "REVIEW_REQUIRED":
            review_pages.append(page_record)
        else:
            excluded_pages.append(page_record)

    page_decisions.sort(key=lambda item: item["page_number"])
    selected_pages.sort(key=lambda item: item["page_number"])
    review_pages.sort(key=lambda item: item["page_number"])
    excluded_pages.sort(key=lambda item: item["page_number"])

    print("Batch size:", BATCH_SIZE)
    print("Total PDF pages:", len(pdf_pages))
    print("Pages with text:", len(pages))
    print("Total page decisions:", len(page_decisions))
    print("Selected pages:", len(selected_pages))
    print("Pages requiring review:", len(review_pages))
    print("Excluded pages:", len(excluded_pages))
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
        "excluded_pages": excluded_pages,
        "llm_page_decisions": page_decisions,
        "errors": errors,
    }

```
