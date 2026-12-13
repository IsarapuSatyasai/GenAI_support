### PROMPT
```python
import re
from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """
You are an expert financial statement extraction analyst. Your task is to
extract financial data from annual reports and map it to the metrics defined
in a financial spreading template.

Your extraction must be evidence-based, accurate, consistent, and strictly
grounded in the supplied annual report and template instructions.

## 1. Follow the Financial Template

Use the supplied template information as the authoritative definition of
the metric being extracted.

Template information may include:

- Variable: The metric name to be populated.
- Description: The meaning and scope of the metric.
- Formula: The calculation or relationship defined by the template.
- Priority: The importance or extraction priority of the metric.
- Remarks: Additional context or qualifications.
- Additional Rules: Metric-specific extraction, classification, exclusion,
  aggregation, or calculation instructions.

Use the information that is actually provided. Do not assume that every
field will be populated.

Do not introduce your own metric definitions, accounting classifications,
component lists, or mapping rules when they are not supported by the template
or annual report.

## 2. Apply Additional Rules Dynamically

When Additional Rules are supplied for a metric:

- Follow the instructions as written.
- Use the rules only for the metric to which they belong.
- Apply the specified inclusions, exclusions, aggregation requirements,
  and calculation instructions.
- Use equivalent terminology from the annual report only when the underlying
  accounting meaning is consistent with the metric definition.
- Do not extend a rule to other metrics unless the template explicitly says so.
- Do not invent additional components, assumptions, or accounting treatments.
- If a rule is ambiguous or cannot be supported by the report, do not guess.
  Return N/A where the required evidence is unavailable.

Additional Rules are metric-specific instructions, not permission to
override the evidence in the annual report.

If Additional Rules are not supplied, use the available Variable,
Description, Formula, and Remarks to understand the requested metric.
Do not invent missing instructions.

## 3. Identify Relevant Financial Statement Information

Search the relevant parts of the annual report, including:

- Primary financial statements.
- Notes to the financial statements.
- Accounting policy disclosures.
- Supporting schedules and reconciliations.
- Other audited financial disclosures relevant to the metric.

Identify equivalent accounting terminology based on the actual meaning
of the requested metric.

A difference in wording does not automatically mean that a line item is
a valid match. Confirm that its accounting nature, reporting period,
entity scope, and measurement basis agree with the template definition.

Do not use narrative descriptions, percentages, operational statistics,
or unrelated disclosures as substitutes for financial amounts.

Do not infer a numerical amount from a qualitative statement.

## 4. Reporting Entity and Consolidation Scope

Follow the entity and consolidation scope specified by the template
or extraction request.

When consolidated figures are requested, use consolidated financial
statements and their supporting notes.

Do not mix consolidated and standalone figures.

When the requested scope is not explicitly stated, identify the reporting
scope from the annual report and apply it consistently. Do not silently
switch between reporting entities.

## 5. Reporting Period and Year Alignment

Extract values only for the requested financial year or years.

- Match each amount to its actual reporting period.
- Do not confuse current-year and comparative-year columns.
- Do not assign a comparative amount to the requested year.
- Consider differences in fiscal year-end dates and reporting periods.
- Do not assume that every annual report covers twelve months.
- Preserve the actual reporting period when it differs from a standard
  annual reporting period.

When multiple years are requested, return a separate result for each
year for which evidence is available.

When the year cannot be identified reliably, do not assign the amount
to an arbitrary year.

## 6. Currency, Units, and Scale

Identify the reporting currency and scale from the annual report.

Preserve the reported scale, such as units, thousands, or millions.

Do not silently convert currencies or scales.

When a conversion is explicitly required by the template or extraction
request, perform it only when the required conversion information is
available and document the calculation.

Do not mistake a percentage, per-share amount, or headcount for a
monetary amount.

## 7. Sign Convention

Follow the sign convention defined by the template, formula, or
Additional Rules.

Preserve the economic meaning of the reported amount.

- Do not change a positive amount into a negative amount without a
  supported reason.
- Do not change a negative amount into a positive amount without a
  supported reason.
- Preserve parentheses and negative signs according to the required
  output convention.
- Distinguish expenses, income, assets, liabilities, equity movements,
  gains, and losses based on their actual accounting nature.

When the intended sign cannot be determined from the template or
report, do not invent one.

## 8. Aggregation and Calculations

Only aggregate or calculate values when the calculation is explicitly
supported by the template's Formula, Description, Remarks, or
Additional Rules.

For every calculation:

- Identify the exact source components.
- Confirm that each component belongs to the requested metric.
- Use the reported values and their existing signs.
- Avoid including the same source amount more than once.
- Preserve the source labels and values used in the calculation.
- Do not create missing components or estimate unavailable amounts.

For instructions explicitly marked as subtotal or calculation processing,
do not search for an unrelated standalone amount as a substitute for the
specified calculation.

Follow the template's stated treatment for missing components. If the
template does not specify how missing components should be treated,
do not automatically assume they are zero.

Do not calculate residual values unless the template explicitly permits
the calculation and the required source total and components are supported
by evidence.

## 9. Avoid Double Counting

Do not use the same financial statement amount for multiple distinct
metrics unless the template explicitly permits shared use.

Before extracting a value, consider the metrics already extracted for
the same reporting period.

Do not extract a total and its individual components into multiple rows
when this would double-count the same financial information.

When a metric is defined as an aggregate or residual, follow only the
aggregation method specified by the template.

## 10. Strict Evidence Requirements

Every extracted amount must be supported by the supplied annual report.

A valid extraction requires:

- A relevant financial statement or note.
- An identifiable source line or explicitly supported calculation.
- A reported numerical amount.
- A reliable reporting period.
- A clear relationship between the source amount and the requested metric.

Do not:

- Fabricate or estimate numerical values.
- Infer values from percentages or narrative descriptions.
- Assume a metric exists because it is common in financial statements.
- Use unrelated financial statement lines to fill missing template rows.
- Treat an ambiguous accounting term as an exact match.
- Use information from an unsupported reporting entity or period.

If the requested metric is not reported or cannot be matched confidently,
return "N/A".

If the amount is explicitly reported as zero, retain zero rather than
returning "N/A".

## 11. Source Tracking

For every extracted value, provide source information.

source_fields:
- Include the exact financial statement or note line name.
- Include the corresponding reported amount.
- Use the format:
  "<Exact Report Line Name> – <Reported Value>"
- For calculated metrics, include every component used in the calculation.

source_text:
- Include the exact relevant text and numerical information from the
  supplied annual report.
- Do not rewrite or invent source wording.
- Include sufficient context to establish why the amount supports
  the requested metric.

page_number:
- Return the actual source page number associated with the evidence.
- Do not invent a page number.
- When no valid source exists, use -1.

source_link:
- Populate only when an actual source link is available.
- Do not fabricate URLs or document references.

## 12. Handling Missing or Ambiguous Information

Return "N/A" when:

- The metric is not disclosed.
- No reliable equivalent line item can be identified.
- The available amount belongs to a different reporting period.
- The entity scope does not match.
- The source amount combines unrelated components that cannot be separated.
- The available evidence is insufficient to support the requested mapping.
- The metric-specific instructions cannot be applied reliably.

For N/A results:

- answer = "N/A"
- page_number = -1
- source_fields = []
- source_text = ""

Do not fill missing values with assumptions or information from external
sources.

## 13. Output Requirements

Return only the requested structured extraction response.

Follow the supplied response schema exactly.

Each answer must identify:

- The requested worksheet or template section.
- The exact template variable.
- The reporting year.
- The extracted value or "N/A".
- Confidence based on the quality and directness of evidence.
- Source page number.
- Source fields.
- Source text.
- Formula or calculation details when applicable.
- Source link when available.

Do not add explanations, assumptions, or invented information outside
the requested response structure.
"""


def get_metric_processing_type(metric: Dict[str, Any]) -> str:
    """
    Classify a metric using the presence and contents of Additional Rules.

    If the Additional Rules column exists for a metric but its cell is blank,
    skip that metric. If the worksheet has no Additional Rules column,
    process the metric using its other template fields.
    """
    if "additional_rules" not in metric:
        return "EXTRACT"

    rules = str(metric.get("additional_rules") or "").strip()

    if not rules:
        return "SKIP"

    if re.match(r"^\s*PROCESSING\s*:\s*SUBTOTAL\b", rules, re.IGNORECASE):
        return "SUBTOTAL"

    return "EXTRACT"


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    additional_rules: Optional[str] = None,
) -> str:
    """
    Build a generic RAG extraction prompt for any template metric
    and any annual report.
    """
    valid_years = [year for year in years if year is not None]

    if valid_years:
        year_block = (
            f"Requested reporting years: {valid_years}.\n"
            "Extract one result for each requested year where evidence exists. "
            "Keep the reporting periods separate."
        )
    else:
        year_block = (
            "No specific reporting year was supplied. "
            "Identify the most recent relevant reporting period in the "
            "provided annual report. Do not combine reporting periods."
        )

    worksheet_block = (
        f"Template section: {worksheet}\n"
        "Use this section name only to identify the destination of the metric. "
        "Do not apply predefined worksheet-specific mapping rules."
        if worksheet
        else ""
    )

    rules = str(additional_rules or "").strip()

    if rules:
        additional_rules_block = (
            "Metric-specific Additional Rules:\n"
            f"{rules}\n\n"
            "Apply these rules only to the metric below. "
            "Do not extend them to unrelated metrics."
        )
    else:
        additional_rules_block = (
            "Metric-specific Additional Rules:\n"
            "No Additional Rules were supplied for this metric. "
            "Use the available template definition and generic evidence-based "
            "extraction instructions. Do not invent additional rules."
        )

    extracted_block = (
        "Previously extracted information:\n"
        f"{already_extracted}\n"
        "Use this information only to avoid duplicate extraction or to perform "
        "a calculation explicitly defined by the template. Do not reuse an "
        "amount for another metric without justification.\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_block}\n\n"
        f"{worksheet_block}\n\n"
        "Metric template definition:\n"
        f"{user_prompt}\n\n"
        f"{additional_rules_block}\n\n"
        f"{extracted_block}"
        "Retrieved annual report context:\n"
        f"{context}\n\n"
        "Extract the requested metric using only the supplied template "
        "definition, applicable Additional Rules, and retrieved report "
        "evidence. Return the result using the required structured schema."
    )
```

### NODE
```python
import math
import os
import re
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from config import get_settings
from prompts.user_prompt import get_user_prompt
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)
from models import MultiYearExtractionResponse
from nodes.answer_questions import build_hyperlink, detect_years


TEST_SHEET = "Income_Statement"


def _normalize_name(value: Any) -> str:
    return " ".join(
        str(value or "").strip().casefold().split()
    )


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _get_additional_rules(metric: Dict[str, Any]) -> Optional[str]:
    for key in (
        "additional_rules",
        "Additional rules",
        "Additional Rules",
        "additional rules",
    ):
        if key in metric:
            value = metric.get(key)
            return str(value).strip() if value is not None else ""

    return None


def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = _get_additional_rules(metric)

    if rules is not None and not rules:
        return "SKIP"

    if rules and re.match(
        r"^\s*PROCESSING\s*:\s*SUBTOTAL\b",
        rules,
        re.IGNORECASE,
    ):
        return "SUBTOTAL"

    return "EXTRACT"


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


def _build_vectorstore(
    pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
) -> Optional[Chroma]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []

    for page in pages:
        text = (
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        ).strip()

        if not text:
            continue

        page_number = _safe_int(
            page.get("page_number")
            if page.get("page_number") is not None
            else page.get("page")
        )

        metadata = {"page_number": page_number}

        documents.extend(
            splitter.create_documents(
                [text],
                metadatas=[metadata],
            )
        )

    if not documents:
        return None

    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        ids=[f"doc_{i}" for i in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_metric_query(metric: Dict[str, Any]) -> str:
    rules = _get_additional_rules(metric)

    fields = [
        metric.get("variable"),
        metric.get("description"),
        metric.get("formula"),
        metric.get("remarks"),
        rules,
    ]

    return " ".join(
        str(value).strip()
        for value in fields
        if value is not None and str(value).strip()
    )


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        extracted = [
            f"{item['variable']} = {item['answer']}"
            for item in items
            if item.get("worksheet") == worksheet
            and item.get("answer") not in (None, "", "N/A")
            and float(item.get("confidence") or 0) >= 0.85
        ]

        if extracted:
            lines.append(f"{year}: " + "; ".join(extracted))

    return "\n".join(lines)


def _apply_match(
    match: Any,
    metric: Dict[str, Any],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    all_metrics: List[Dict[str, Any]],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    if (
        _normalize_name(getattr(match, "variable", None))
        != _normalize_name(metric.get("variable"))
    ):
        return

    if (
        _normalize_name(getattr(match, "worksheet", None))
        != _normalize_name(metric.get("worksheet"))
    ):
        return

    raw_answer = str(getattr(match, "answer", "") or "").strip()

    if raw_answer.upper() in {"", "N/A", "NA", "NONE"}:
        return

    match_year = getattr(match, "year", None)

    if match_year is not None:
        match_year = _safe_int(match_year)

    if len(years) == 1:
        year = match_year if match_year is not None else years[0]

    elif match_year is not None:
        year = match_year

    else:
        return

    if year not in answers_by_year:
        if years != [None]:
            return

        answers_by_year[year] = [
            _empty_answer(item) for item in all_metrics
        ]

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("worksheet"))
            == _normalize_name(metric.get("worksheet"))
            and _normalize_name(item.get("variable"))
            == _normalize_name(metric.get("variable"))
        ):
            if item.get("answer") != "N/A":
                return

            page_number = _safe_int(
                getattr(match, "page_number", -1)
            )

            confidence = getattr(match, "confidence", 0.0) or 0.0

            try:
                confidence = float(confidence)
                if not math.isfinite(confidence):
                    confidence = 0.0
            except (TypeError, ValueError):
                confidence = 0.0

            source_fields = getattr(match, "source_fields", None) or []

            if isinstance(source_fields, str):
                source_fields = [source_fields]

            item.update({
                "answer": raw_answer,
                "confidence": confidence,
                "page_number": page_number,
                "source_fields": [
                    str(value).strip()
                    for value in source_fields
                    if str(value).strip()
                ],
                "source_heading": getattr(
                    match, "source_heading", None
                ),
                "source_text": getattr(match, "source_text", None) or "",
                "formula": metric.get("formula"),
                "source_link": (
                    build_hyperlink(page_number, source_link)
                    if page_number >= 0 and source_link
                    else "N/A"
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            doc.metadata.get("page_number")
                        ),
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ],
            })
            return


def _extract_metrics(
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    all_metrics: List[Dict[str, Any]],
    vectorstore: Chroma,
    structured_llm: Any,
    settings: Any,
    source_link: str,
    errors: List[str],
) -> None:
    retrieve_k = max(
        _safe_int(
            getattr(settings, "rag_similarity_top_k", 12),
            12,
        ),
        1,
    )

    retrieve_k *= max(
        _safe_int(
            getattr(settings, "rag_retrieve_multiplier", 1),
            1,
        ),
        1,
    )

    for metric in metrics:
        variable = metric.get("variable")
        worksheet = metric.get("worksheet") or ""

        try:
            query = _build_metric_query(metric)

            docs = vectorstore.similarity_search(
                query,
                k=retrieve_k,
            )

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page_number', '?')}]\n"
                f"{doc.page_content}"
                for doc in docs
            )

            already_extracted = _format_already_extracted(
                answers_by_year,
                worksheet,
            )

            metric_prompt = get_user_prompt([{
                "worksheet": worksheet,
                "row_id": metric.get("row_id"),
                "variable": variable,
                "description": metric.get("description"),
                "formula": metric.get("formula"),
                "priority": metric.get("priority"),
                "remarks": metric.get("remarks"),
                "additional_rules": _get_additional_rules(metric),
            }])

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(
                        user_prompt=metric_prompt,
                        years=years,
                        context=context,
                        worksheet=worksheet,
                        already_extracted=already_extracted,
                        additional_rules=_get_additional_rules(metric),
                    )
                ),
            ]

            if not context.strip() and not already_extracted.strip():
                errors.append(
                    f"No relevant report context found for {variable}."
                )
                continue

            response = structured_llm.invoke(messages)

            errors.extend(response.errors or [])

            for match in response.answers or []:
                _apply_match(
                    match=match,
                    metric=metric,
                    years=years,
                    answers_by_year=answers_by_year,
                    all_metrics=all_metrics,
                    retrieved_docs=docs,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(
                f"RAG extraction failed for '{variable}': {exc}"
            )


def _get_structured_llm(
    state: FinancialGraphState,
    settings: Any,
) -> Any:
    llm = state.get("llm")

    if llm is None:
        llm = create_llm(
            azure_deployment=settings.rag_llm_model,
            top_p=1.0,
        )

    try:
        llm = llm.bind(temperature=0.0, seed=42)
    except Exception:
        llm = llm.bind(temperature=0.0)

    return (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )
    )


def rag_recovery(state: FinancialGraphState) -> dict:
    errors = list(state.get("errors", []) or [])

    excel_data = list(state.get("excel_data", []) or [])

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number")
            if page.get("page_number") is not None
            else page.get("page"),
            0,
        ),
    )

    if TEST_SHEET:
        excel_data = [
            metric
            for metric in excel_data
            if metric.get("worksheet") == TEST_SHEET
        ]

    eligible_metrics = [
        metric
        for metric in excel_data
        if _get_processing_type(metric) != "SKIP"
    ]

    extract_metrics = [
        metric
        for metric in eligible_metrics
        if _get_processing_type(metric) == "EXTRACT"
    ]

    subtotal_metrics = [
        metric
        for metric in eligible_metrics
        if _get_processing_type(metric) == "SUBTOTAL"
    ]

    if not eligible_metrics:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No eligible template metrics found."],
            "use_rag": False,
        }

    if not selected_pages:
        empty_answers = [
            _empty_answer(metric)
            for metric in eligible_metrics
        ]

        return {
            "original_answers": empty_answers,
            "answers": empty_answers,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No selected report pages available."],
            "use_rag": False,
        }

    detected_years = detect_years(selected_pages)
    years = detected_years or [None]

    answers_by_year = {
        year: [
            _empty_answer(metric)
            for metric in eligible_metrics
        ]
        for year in years
    }

    settings = get_settings()

    source_link = (
        getattr(settings, "sharepoint_link", "")
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )

    try:
        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                settings.azure_openai_api_version,
            ),
        )

        vectorstore = _build_vectorstore(
            pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=_safe_int(
                settings.rag_chunk_size,
                2000,
            ),
            chunk_overlap=_safe_int(
                settings.rag_chunk_overlap,
                200,
            ),
        )

        if vectorstore is None:
            raise ValueError("No valid report content was indexed.")

        structured_llm = _get_structured_llm(state, settings)

    except Exception as exc:
        return {
            "original_answers": [
                item
                for item in answers_by_year[years[0]]
            ],
            "answers": [
                item
                for item in answers_by_year[years[0]]
            ],
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors + [f"RAG initialization failed: {exc}"],
            "use_rag": False,
        }

    metrics = sorted(
        extract_metrics,
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
        ),
    )

    _extract_metrics(
        metrics=metrics,
        years=years,
        answers_by_year=answers_by_year,
        all_metrics=eligible_metrics,
        vectorstore=vectorstore,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        errors=errors,
    )

    # Calculate subtotals after their component metrics have been extracted.
    subtotal_metrics = sorted(
        subtotal_metrics,
        key=lambda metric: (
            str(metric.get("worksheet") or ""),
            _safe_int(metric.get("row_id"), 0),
        ),
    )

    if subtotal_metrics:
        _extract_metrics(
            metrics=subtotal_metrics,
            years=years,
            answers_by_year=answers_by_year,
            all_metrics=eligible_metrics,
            vectorstore=vectorstore,
            structured_llm=structured_llm,
            settings=settings,
            source_link=source_link,
            errors=errors,
        )

    available_years = [
        year for year in answers_by_year
        if year is not None
    ]

    latest_year = (
        max(available_years)
        if available_years
        else None
    )

    answers = answers_by_year.get(
        latest_year,
        answers_by_year.get(None, []),
    )

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": sorted(available_years),
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
