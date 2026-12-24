### SELECT_PAGE_LLM
```python

"""Select relevant annual report pages for a fixed CreditLens template."""

import json
import re
from typing import Any, Dict, List, Literal, Set

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 12000
MAX_CONTEXT_CHARACTERS = 1500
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


class MetricMapping(BaseModel):
    """CreditLens variable supported by a page."""

    variable: str = Field(
        description="Exact variable name from the CreditLens template."
    )
    relationship: Literal[
        "direct_value",
        "breakdown",
        "explanatory_note",
        "accounting_policy",
    ] = Field(
        description="How the page supports the template variable."
    )
    evidence: str = Field(
        description="Exact text excerpt from the current PDF page."
    )


class PageDecision(BaseModel):
    """Classification and metric mapping for one PDF page."""

    page_number: int
    status: DecisionStatus
    reporting_scope: ReportingScope
    page_type: PageType
    matched_metrics: List[MetricMapping] = Field(default_factory=list)
    reason: str


class BatchPageSelectionDecision(BaseModel):
    """Decisions returned for a batch of PDF pages."""

    decisions: List[PageDecision]


def _get_page_number(
    page_record: Dict[str, Any],
    index: int,
) -> int:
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


def _normalize_text(value: str) -> str:
    """Normalize text for matching and duplicate checks."""

    return re.sub(r"\s+", " ", value).strip().lower()


def _prepare_pages(
    pdf_pages: List[Any],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Normalize all pages without assuming a report structure."""

    prepared_pages = []
    initial_decisions = []
    errors = []
    seen_page_numbers: Set[int] = set()

    for index, page in enumerate(pdf_pages):
        page_record, full_text = _get_page_record(page)
        page_number = _get_page_number(page_record, index)

        if page_number in seen_page_numbers:
            errors.append(
                f"Duplicate physical page number: {page_number}."
            )
            initial_decisions.append({
                "page_number": page_number,
                "status": "REVIEW_REQUIRED",
                "reporting_scope": "unknown",
                "page_type": "other",
                "matched_metrics": [],
                "reason": "Duplicate physical page number detected.",
            })
            continue

        seen_page_numbers.add(page_number)

        if not full_text:
            initial_decisions.append({
                "page_number": page_number,
                "status": "REVIEW_REQUIRED",
                "reporting_scope": "unknown",
                "page_type": "other",
                "matched_metrics": [],
                "reason": "No extracted text is available.",
            })
            errors.append(
                f"Page {page_number}: No extracted text available."
            )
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
    """Provide limited context from adjacent physical PDF pages."""

    context = []

    for neighbor_index in (index - 1, index + 1):
        if 0 <= neighbor_index < len(pages):
            neighbor = pages[neighbor_index]

            context.append({
                "page_number": neighbor["page_number"],
                "text": neighbor["text"][:MAX_CONTEXT_CHARACTERS],
            })

    return json.dumps(context, ensure_ascii=False)


def _build_messages(
    batch: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
    expected_scope: str,
) -> List[Any]:
    """Build a report-independent, template-driven prompt."""

    system_prompt = """
You are an expert financial document analyst supporting
CreditLens financial spreading.

Your task is to identify annual report pages that contain information
required to populate or interpret the supplied CreditLens template.

The CreditLens template is the fixed reference.
The annual report is an unknown document. Do not assume a particular
company, industry, country, accounting standard, document structure,
page order, terminology, or reporting format.

DOCUMENT UNDERSTANDING

1. Interpret the actual content of every supplied page.
2. Identify its financial reporting scope, such as consolidated,
   parent-company, standalone, subsidiary, segment, other, or unknown.
3. Identify its page type based on its actual content.
4. Use neighboring pages as context to understand continuation pages,
   note disclosures, and section transitions.
5. Do not infer section membership from physical page numbers.
6. Do not assume that similar headings always have identical meanings.

TEMPLATE MAPPING

1. Use only the supplied CreditLens template variables.
2. Map a page to a variable only when its content supports that variable.
3. Recognize equivalent financial terminology and accounting terminology.
4. Consider direct values, financial breakdowns, explanatory notes,
   and accounting policies.
5. A note can be relevant even when it does not contain a direct
   financial statement value.
6. Do not invent variable names or financial information.
7. Do not map a page to a variable based only on generic financial
   terminology.

REPORTING SCOPE

The expected reporting scope is supplied separately.
Use it to determine which reporting entity's information is required.
If it is unspecified, do not assume consolidated or standalone scope.
Identify the actual scope and flag ambiguity where necessary.

PAGE CLASSIFICATION

RELEVANT:
The page supports at least one CreditLens template variable and
belongs to the required reporting scope.

NOT_RELEVANT:
The page does not support the supplied template or belongs to a
reporting scope that is outside the required scope.

REVIEW_REQUIRED:
The page may be relevant, but its scope, content, or metric mapping
cannot be established reliably.

EVIDENCE

For every mapped variable, provide a short exact excerpt from the
current page. Do not quote neighboring pages as current-page evidence.

A page should not be marked RELEVANT without at least one valid
template variable mapping and corresponding evidence.

OUTPUT

Return exactly one decision for every supplied page.
Preserve the original physical PDF page number.
Do not omit pages or return duplicate decisions.
Use REVIEW_REQUIRED when information is ambiguous.
"""

    pages_text = []

    for item in batch:
        pages_text.append({
            "page_number": item["page_number"],
            "current_page_content": item["text"][:MAX_PAGE_CHARACTERS],
            "neighboring_pages": item["neighbor_context"],
        })

    human_prompt = f"""
EXPECTED REPORTING SCOPE:
{expected_scope}

CREDITLENS TEMPLATE METRICS:
{json.dumps(template_metrics, ensure_ascii=False, default=str)}

PAGES TO EVALUATE:
{json.dumps(pages_text, ensure_ascii=False)}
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
) -> PageDecision:
    """Validate page evidence, metric references, and reporting scope."""

    validated_mappings = []

    normalized_page_text = _normalize_text(page_text)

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

    if decision.status == "RELEVANT":
        if not validated_mappings:
            decision.status = "REVIEW_REQUIRED"
            decision.reason = (
                "No valid template variable mapping with verifiable "
                f"page evidence. Original assessment: {decision.reason}"
            )

        elif (
            expected_scope != "unspecified"
            and decision.reporting_scope == "unknown"
        ):
            decision.status = "REVIEW_REQUIRED"
            decision.reason = (
                "The reporting scope could not be established."
            )

        elif (
            expected_scope != "unspecified"
            and decision.reporting_scope != expected_scope
        ):
            decision.status = "NOT_RELEVANT"
            decision.reason = (
                "The page reporting scope does not match the "
                "required CreditLens reporting scope."
            )

    return decision


def _invoke_single_page(
    structured_llm: Any,
    item: Dict[str, Any],
    template_metrics: List[Dict[str, Any]],
    valid_metrics: Set[str],
    expected_scope: str,
) -> PageDecision:
    """Retry an individual page if its batch decision is missing."""

    response = structured_llm.invoke(
        _build_messages(
            [item],
            template_metrics,
            expected_scope,
        )
    )

    if len(response.decisions) != 1:
        raise ValueError(
            "Expected exactly one decision for the individual page."
        )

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
        expected_scope,
    )


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Select relevant annual report pages for CreditLens."""

    llm = state.get("llm")
    pdf_pages = state.get("pdf_pages", []) or []
    excel_data = state.get("excel_data", []) or []
    errors = list(state.get("errors", []) or [])

    # Set this in graph state when the template has a defined
    # consolidated, parent-company, or standalone reporting scope.
    expected_scope = str(
        state.get("expected_reporting_scope") or "unspecified"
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
        expected_scope = "unspecified"
        errors.append(
            "Unrecognized expected reporting scope. "
            "Scope matching will be treated as unspecified."
        )

    if llm is None:
        return {
            "selected_pages": [],
            "review_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["LLM is not available."],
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

    for index, item in enumerate(prepared_pages):
        item["neighbor_context"] = _build_neighbor_context(
            prepared_pages,
            index,
        )

    structured_llm = llm.with_structured_output(
        BatchPageSelectionDecision
    )

    for start in range(0, len(prepared_pages), BATCH_SIZE):
        batch = prepared_pages[start:start + BATCH_SIZE]
        expected_pages = {
            item["page_number"] for item in batch
        }
        decision_map = {}

        try:
            response = structured_llm.invoke(
                _build_messages(
                    batch,
                    template_metrics,
                    expected_scope,
                )
            )

            for decision in response.decisions:
                page_number = decision.page_number

                if page_number not in expected_pages:
                    errors.append(
                        f"Unexpected page {page_number} returned "
                        "by the LLM."
                    )
                    continue

                if page_number in decision_map:
                    errors.append(
                        f"Duplicate decision for page {page_number}."
                    )
                    continue

                decision_map[page_number] = decision

        except Exception as exc:
            errors.append(
                f"Batch starting at page {batch[0]['page_number']} "
                f"failed: {exc}"
            )

        for item in batch:
            page_number = item["page_number"]
            decision = decision_map.get(page_number)

            if decision is not None:
                decision = _validate_decision(
                    decision,
                    item["text"],
                    valid_metrics,
                    expected_scope,
                )
            else:
                retry_error = None

                for _ in range(MAX_RETRY_ATTEMPTS):
                    try:
                        decision = _invoke_single_page(
                            structured_llm,
                            item,
                            template_metrics,
                            valid_metrics,
                            expected_scope,
                        )
                        break
                    except Exception as exc:
                        retry_error = exc

                if decision is None:
                    decision = PageDecision(
                        page_number=page_number,
                        status="REVIEW_REQUIRED",
                        reporting_scope="unknown",
                        page_type="other",
                        matched_metrics=[],
                        reason=(
                            "LLM decision failed after retries: "
                            f"{retry_error}"
                        ),
                    )

            decision_data = decision.model_dump()
            decision_data["source_index"] = (
                prepared_pages.index(item)
            )
            page_decisions.append(decision_data)

            page_record = item["page_record"]
            page_record.update({
                "llm_status": decision.status,
                "llm_reporting_scope": decision.reporting_scope,
                "llm_page_type": decision.page_type,
                "llm_matched_metrics": [
                    mapping.model_dump()
                    for mapping in decision.matched_metrics
                ],
                "llm_selection_reason": decision.reason,
            })

    selected_pages = []
    review_pages = []
    excluded_pages = []

    decisions_by_page = {
        decision["page_number"]: decision
        for decision in page_decisions
    }

    for item in prepared_pages:
        page_number = item["page_number"]
        decision = decisions_by_page.get(page_number)

        if decision is None:
            continue

        page_record = item["page_record"]

        if decision["status"] == "RELEVANT":
            selected_pages.append(page_record)
        elif decision["status"] == "REVIEW_REQUIRED":
            review_pages.append(page_record)
        else:
            excluded_pages.append(page_record)

    for decision in page_decisions:
        if decision["status"] != "REVIEW_REQUIRED":
            continue

        page_number = decision["page_number"]

        if not any(
            page["page_number"] == page_number
            for page in review_pages
        ):
            review_pages.append({
                "page_number": page_number,
                "llm_status": "REVIEW_REQUIRED",
                "llm_selection_reason": decision["reason"],
            })

    page_decisions.sort(key=lambda item: item["page_number"])
    selected_pages.sort(key=lambda item: item["page_number"])
    review_pages.sort(key=lambda item: item["page_number"])
    excluded_pages.sort(key=lambda item: item["page_number"])

    print("Total PDF pages:", len(pdf_pages))
    print("Pages evaluated by LLM:", len(prepared_pages))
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
