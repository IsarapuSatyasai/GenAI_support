# RAG Recovery for Financial Spreading

This README contains a template-driven RAG recovery implementation.

## Design

1. The recovery prompt contains only generic financial extraction rules. It has no worksheet-specific rule map.
2. Income Statement mapping instructions are stored as metric-level Additional Rules in the template.
3. Each non-calculated metric is retrieved independently from an in-memory Chroma index.
4. Both the metric Description and Additional Rules are included in retrieval and extraction.
5. LangChain in-memory chat history remembers supported extractions during the current node execution and helps avoid allocating one source line to multiple metrics.
6. Formula-driven rows are skipped and left for the downstream calculation engine.
7. The node does not calculate subtotals or perform worksheet-specific reconciliation.

Memory is temporary. It is cleared when the node execution finishes and is not persisted across reports or separate runs.

## File placement

Create or replace these files in the financial-spreading project:

- prompts/rag_recovery_prompt.py
- templates/creditlens_additional_rules.py
- nodes/rag_recovery.py

Create an empty templates/__init__.py if the templates directory is not already a Python package.

The code uses existing project modules:
- prompts.system_prompt.SYSTEM_PROMPT
- graph.graph_state.FinancialGraphState
- models.MultiYearExtractionResponse
- nodes.answer_questions.detect_years
- nodes.answer_questions.normalize_answer_sign
- nodes.answer_questions.build_hyperlink
- custom_lcel_components.llm.create_llm
- config.get_settings

---

## 1. Generic RAG recovery prompt

File: prompts/rag_recovery_prompt.py

The prompt inherits the shared financial extraction system prompt and adds RAG evidence requirements. There are no Income Statement, Balance Sheet, Off-Balance-Sheet, or metadata worksheet rules in this module.

~~~python
"""Generic prompts for template-driven RAG financial extraction."""

from typing import List, Optional

from prompts.system_prompt import SYSTEM_PROMPT


RAG_RECOVERY_SYSTEM_PROMPT = (
    SYSTEM_PROMPT.replace(
        "ExtractionResponse schema",
        "MultiYearExtractionResponse schema",
    )
    + """

## Additional RAG recovery requirements

1. Use only retrieved report chunks supplied in the current request as
   evidence for the metric being extracted.
2. The metric Description defines the accounting meaning of the requested
   variable. Apply its Additional Rules as mandatory mapping instructions.
   A similar label is not sufficient when the accounting meaning differs.
3. The worksheet name is provided for output alignment only. Do not infer
   metric meaning from the worksheet name.
4. Search retrieved evidence for relevant statement lines, note
   disclosures, synonyms, and comparative-year columns. Do not assume
   that the first matching label is the correct source.
5. Conversation memory can identify amounts and source lines already
   allocated to other metrics. Memory is not source evidence and must
   never be used to create or support a new value.
6. Do not reuse a previously allocated source line for another metric
   unless the current metric's Additional Rules explicitly require a
   residual calculation. When a residual is required, show all components.
7. A non-calculated answer must be directly supported by retrieved
   context. Return N/A when the line, amount, year, unit, or classification
   cannot be established from that context.
8. Every found answer must include source_fields, source_heading,
   source_text, and the PDF page number. source_text must quote relevant
   retrieved evidence and include the amount used.
9. Return one answer for each requested metric and fiscal year. Set
   worksheet and variable to the exact template names.
10. Do not calculate formula-driven template rows. Return N/A for them
    and preserve the template formula for downstream calculation.

Return a single structured response matching MultiYearExtractionResponse.
Do not add prose outside the structured response.
"""
)


def build_rag_recovery_user_prompt(
    *,
    worksheet: str,
    variable: str,
    description: str,
    additional_rules: str,
    years: List[Optional[int]],
    context: str,
    formula: Optional[str] = None,
) -> str:
    """Build a focused extraction request for one template metric."""

    requested_years = [year for year in years if year is not None]
    if requested_years:
        period_instruction = (
            f"Requested fiscal years: {requested_years}. "
            "Return one answer for each requested year only."
        )
    else:
        period_instruction = (
            "No fiscal year could be identified reliably. Extract only "
            "the most recent period clearly identified in the retrieved "
            "context and set year to null."
        )

    if formula and str(formula).strip():
        formula_text = (
            f"Formula: {formula}\n"
            "This is a calculated template row. Do not extract or "
            "calculate a replacement value; return N/A.\n"
        )
    else:
        formula_text = (
            "Formula: None. Extract only a directly supported source value.\n"
        )

    return f"""
RECOVERY TASK
Extract the requested template metric from the retrieved financial report
chunks. Follow the shared system prompt and all metric-level template rules.

{period_instruction}

METRIC TEMPLATE
Worksheet: {worksheet}
Variable: {variable}
Description:
{description or "No description was supplied."}

Additional Rules:
{additional_rules or "No extra metric-level rules were supplied."}

{formula_text}
EXTRACTION REQUIREMENTS
- Apply both the Description and Additional Rules. They are mandatory.
- Match the requested year and the correct comparative column.
- Preserve the report's printed units, currency, and scale.
- Follow the sign convention in the shared system prompt.
- Do not reuse amounts or source lines already allocated to other metrics.
- Use note disclosures when they directly support the requested metric.
- Return N/A rather than using a weak, indirect, or unrelated match.
- For every found value, provide the exact source line and value in
  source_fields, a source_heading, verbatim supporting source_text, and
  the PDF page number.
- Do not infer missing values from subtotals or unrelated amounts.

RETRIEVED REPORT CHUNKS
{context or "No relevant chunks were retrieved. Return N/A for this metric."}
""".strip()
~~~

---

## 2. Income Statement template Additional Rules

File: templates/creditlens_additional_rules.py

These instructions belong to the template, not the generic recovery prompt. Each non-calculated Income Statement metric has an individual Additional Rules entry. Formula-driven rows are deliberately excluded.

For other worksheets, the helper uses Additional Rules already present on the metric dictionary, or the existing remarks field as a compatibility fallback. No worksheet-wide rule map is used.

~~~python
"""Metric-level Additional Rules for the CreditLens template."""

from typing import Any, Dict, Iterable, List


CALCULATED_METRIC_NAMES = {
    "gross income",
    "sustainable ebitda",
    "ebitda",
    "ebit",
    "ebt",
    "net income before extraordinaries",
    "net income",
    "dividends and adjustments",
}


INCOME_STATEMENT_ADDITIONAL_RULES = {
    "net sales 1": (
        "Map primary operating revenue, such as revenue, net sales, "
        "turnover, or non-interest revenue, to this row. Use the primary "
        "operating revenue line from the face of the consolidated "
        "Income Statement."
    ),
    "net sales 2": (
        "Use only a second distinct operating revenue stream separately "
        "captioned on the face of the consolidated Income Statement. "
        "Do not split one revenue total or use segment disaggregation "
        "from notes."
    ),
    "net sales 3": (
        "Use only a third distinct operating revenue stream separately "
        "captioned on the face of the consolidated Income Statement. "
        "Do not split one revenue total or use segment disaggregation "
        "from notes."
    ),
    "cost of goods sold 1": (
        "Extract the primary direct cost of products or services sold. "
        "Use the separately reported cost line that directly relates "
        "to primary operating revenue. Return a negative expense."
    ),
    "cost of goods sold 2": (
        "Extract a second distinct direct cost of sales, such as "
        "transaction or processing costs, only when separately captioned. "
        "Do not reuse the amount allocated to Cost of Goods Sold 1. "
        "Return a negative expense."
    ),
    "cost of goods sold 3": (
        "Use only when a third distinct direct cost-of-sales line is "
        "separately reported. Do not divide or duplicate another cost "
        "line. Return a negative expense."
    ),
    "3rd party svc's (sub-contr work)": (
        "Extract external contractor, freelancer, outsourced-service, "
        "or subcontracted-work expenses when separately disclosed. "
        "Search operating-expense notes as well as the primary statement. "
        "Return a negative expense."
    ),
    "change in inventories": (
        "Extract the separately reported change in inventories only "
        "when it is part of the income-statement cost calculation. "
        "Do not use a cash flow working-capital movement. Apply the "
        "income-statement sign convention."
    ),
    "other income": (
        "Extract separately reported operating or non-core income "
        "presented within the Income Statement. Do not use cash receipts, "
        "total comprehensive income, or unrelated balance-sheet movements."
    ),
    "salaries": (
        "Extract salaries and wages from the employee-cost disclosure. "
        "Do not use a total employee-cost figure if it includes pension, "
        "social security, share-based compensation, or other employee "
        "costs mapped to separate variables. Return a negative expense."
    ),
    "pension costs & empl benefit - cash": (
        "Extract employer pension contributions and cash-settled "
        "post-employment benefit expense. Do not include share-based "
        "compensation or separately mapped salaries. Return a negative "
        "expense."
    ),
    "pension costs & empl benefit - non-cash": (
        "Extract only separately disclosed non-cash pension or "
        "post-employment benefit expense. Do not infer a non-cash amount "
        "from a combined employee-benefit total. Return a negative expense."
    ),
    "share options & assoc costs - non-cash": (
        "Extract share-based payment expense, including employee share "
        "options and associated equity-settled compensation. If sourced "
        "from a cash flow reconciliation, reverse a positive non-cash "
        "add-back to the negative expense sign. Do not include cash-settled "
        "awards unless the metric definition requires them."
    ),
    "other labour costs": (
        "Extract remaining employee-related costs not already allocated "
        "to Salaries, Pension Costs, or Share Options. This may include "
        "social security, payroll taxes, and other statutory staff costs. "
        "Do not use a combined social-security-and-pension figure when "
        "pension is separately disclosed. Return a negative expense."
    ),
    "operating lease payments": (
        "Extract lease rental expense recognised in operating expenses, "
        "including short-term or low-value lease expense when separately "
        "disclosed. Do not use lease-liability principal payments or "
        "undiscounted future lease commitments. Return a negative expense."
    ),
    "operational provisions - cash": (
        "Extract a separately reported cash operating provision charge "
        "only when it is outside other operating expenses and its cash "
        "nature is explicitly supported. Do not extract provision balances "
        "or cash flow movements. Return a negative expense."
    ),
    "operational provisions - non-cash": (
        "Extract a separately reported non-cash operating provision charge "
        "only when it is outside other operating expenses. Do not extract "
        "allowance movements already included in an operating-expense "
        "total. Return a negative expense."
    ),
    "general costs": (
        "Use total other operating expenses as the starting point only "
        "when the metric definition requires a residual. Deduct amounts "
        "already allocated to Third Party Services and Operating Lease "
        "Payments only when those components are included in that total. "
        "Include the total and each deducted component in source_fields. "
        "Do not deduct a component twice. Return a negative expense."
    ),
    "op result of to be discontinued oper.": (
        "Extract the result from discontinued operations only when the "
        "consolidated Income Statement or its supporting note explicitly "
        "presents the amount. Do not use discontinued-operation revenue, "
        "assets, or cash flows as the result."
    ),
    "non-recurring operational inc - cash": (
        "Extract operating income explicitly identified as non-recurring "
        "and separately supported as cash-related. Do not classify ordinary "
        "operating income as non-recurring. Return a positive amount."
    ),
    "non-recurring operational inc - non-cash": (
        "Extract operating income explicitly identified as non-recurring "
        "and non-cash. Do not infer the cash or non-cash classification. "
        "Return a positive amount."
    ),
    "book gains on disposal": (
        "Extract a gain on disposal of property, plant and equipment or "
        "other assets only when separately disclosed. Do not use disposal "
        "proceeds. Return a positive gain."
    ),
    "non-recurring operational exp - cash": (
        "Extract an operating expense explicitly identified as non-recurring "
        "and cash-related. Do not classify ordinary recurring expenses as "
        "non-recurring. Return a negative expense."
    ),
    "non-recurring operational exp - non-cash": (
        "Extract an operating expense explicitly identified as non-recurring "
        "and non-cash. Do not infer the cash or non-cash classification. "
        "Return a negative expense."
    ),
    "book losses on disposal": (
        "Extract a loss on disposal of property, plant and equipment or "
        "other assets only when separately disclosed. Do not use disposal "
        "proceeds or the carrying amount of the disposed asset. "
        "Return a negative loss."
    ),
    "depreciation": (
        "Extract depreciation expense for property, plant and equipment "
        "and right-of-use assets. Combine them only when both are separately "
        "disclosed and the template expects one total. Do not include "
        "intangible amortisation. Return a negative expense."
    ),
    "impairment charges on intangibles": (
        "Extract impairment charges relating specifically to intangible "
        "assets. Do not include tangible-asset or financial-asset impairment "
        "unless the report classifies it within this line. Return a "
        "negative expense."
    ),
    "impairment charges on tang fixed assets": (
        "Extract impairment charges relating specifically to tangible "
        "fixed assets or property, plant and equipment. Do not include "
        "intangible or financial-asset impairment. Return a negative expense."
    ),
    "impairment charges on financial assets": (
        "Extract impairment charges relating specifically to financial "
        "assets. Do not substitute an impairment allowance balance or "
        "a cash flow adjustment. Return a negative expense."
    ),
    "unrealised gains & losses on inv prop": (
        "Extract the unrealised fair-value movement on investment property "
        "only when separately reported in profit or loss. Preserve whether "
        "the movement is a gain or a loss."
    ),
    "amortisation": (
        "Extract amortisation expense for intangible assets. Do not include "
        "depreciation of tangible or right-of-use assets. Return a "
        "negative expense."
    ),
    "interest received - cash": (
        "Extract separately reported interest income or interest received "
        "that the source identifies as cash-related. Do not use total "
        "finance income when it includes other financial gains. Return "
        "a positive amount."
    ),
    "interest received - non-cash": (
        "Extract only separately identified non-cash interest income. "
        "Do not infer a non-cash component from total finance income or "
        "reuse an amount allocated to another financial-income row."
    ),
    "interest paid - cash": (
        "Extract interest expense or interest paid identified as "
        "cash-related. Do not include lease principal repayments. "
        "Return a negative amount."
    ),
    "interest paid - non-cash": (
        "Extract only separately identified non-cash interest expense. "
        "Do not infer a non-cash amount from total finance expense or "
        "reuse finance expense already included in another net result."
    ),
    "non-discretionary dividend - cash": (
        "Extract a non-discretionary dividend charge only when recognised "
        "in the Income Statement and identified as cash-related. Do not "
        "use ordinary equity distributions from the Statement of Changes "
        "in Equity."
    ),
    "non-discretionary dividend - non-cash": (
        "Extract a non-discretionary dividend charge only when recognised "
        "in the Income Statement and identified as non-cash. Do not infer "
        "a non-cash amount or use ordinary equity distributions."
    ),
    "income from subs/affiliates - cash": (
        "Extract income from subsidiaries or affiliates only when "
        "separately reported and identified as cash-related. Do not use "
        "subsidiary revenue or the carrying value of an investment."
    ),
    "income from subs/affiliates- non-cash": (
        "Extract income from subsidiaries or affiliates only when "
        "separately reported and identified as non-cash. Do not infer "
        "the classification from an investment balance or subsidiary revenue."
    ),
    "income from other finan assets - cash": (
        "Extract the financial result attributable to other financial "
        "assets using the report's explicit breakdown. When the metric "
        "definition requires a net finance result, use total finance "
        "income less total finance expense and do not deduct Interest "
        "Received again. Include all components in source_fields. Do not "
        "mix foreign-exchange or fair-value amounts already allocated "
        "to separate rows."
    ),
    "income from other finan assets- non-cash": (
        "Extract separately disclosed non-cash fair-value remeasurement "
        "gains or losses on financial assets. Do not use a net other "
        "financial-results line if it also contains foreign-exchange or "
        "derivative movements mapped elsewhere."
    ),
    "income tax - cash": (
        "Extract current income tax expense only when the current-tax "
        "amount is separately identified. Do not map total income tax "
        "expense here when deferred tax is separately disclosed. "
        "Return a negative amount."
    ),
    "income tax - non-cash": (
        "Extract deferred income tax expense or benefit only when "
        "separately identified. Preserve the direction of a tax benefit. "
        "Do not infer deferred tax from a combined total."
    ),
    "other taxes": (
        "Extract taxes charged to profit or loss other than income tax "
        "only when separately disclosed. Do not include VAT, payroll "
        "withholding, or taxes collected on behalf of third parties unless "
        "recognised as an expense of the reporting entity."
    ),
    "extraordinary gains - cash": (
        "Extract a gain explicitly classified as extraordinary and "
        "supported as cash-related. Do not classify ordinary operating "
        "or financial income as extraordinary."
    ),
    "extraordinary gains - non-cash": (
        "Extract a gain explicitly classified as extraordinary and "
        "supported as non-cash. Do not infer the cash or non-cash "
        "classification."
    ),
    "forex gains": (
        "Extract the net foreign-exchange gain when the report identifies "
        "a gain for the requested year. If the disclosed net foreign-"
        "exchange result is a loss, leave this row N/A and use Forex "
        "Losses instead. Do not use currency translation differences "
        "recognised only in other comprehensive income."
    ),
    "extraordinary losses - cash": (
        "Extract a loss explicitly classified as extraordinary and "
        "supported as cash-related. Do not classify ordinary operating "
        "or financial expenses as extraordinary. Return a negative amount."
    ),
    "extraordinary losses - non-cash": (
        "Extract a loss explicitly classified as extraordinary and "
        "supported as non-cash, including a separately identified non-cash "
        "remeasurement loss when classified as extraordinary. Return a "
        "negative amount."
    ),
    "forex losses": (
        "Extract the net foreign-exchange loss when the report identifies "
        "a loss for the requested year. If the disclosed net foreign-"
        "exchange result is a gain, leave this row N/A and use Forex Gains "
        "instead. Do not use currency translation differences recognised "
        "only in other comprehensive income. Return a negative amount."
    ),
    "minority interest - cash": (
        "Extract the amount attributable to non-controlling interests only "
        "when the source separately identifies a cash-related amount. "
        "Do not substitute total non-controlling interests in equity."
    ),
    "minority interest - non-cash": (
        "Extract the amount attributable to non-controlling interests only "
        "when the source separately identifies a non-cash amount. Do not "
        "infer the cash or non-cash classification."
    ),
    "dividends - share capital": (
        "Extract a dividend related to share capital only when explicitly "
        "presented in the Income Statement. Do not use the Statement of "
        "Changes in Equity or a proposed dividend disclosed after the "
        "reporting date."
    ),
    "dividends - personal withdrawals": (
        "Extract personal withdrawals only when explicitly presented as "
        "an Income Statement item. Do not use owner drawings or equity "
        "movements from another statement."
    ),
    "dividends - preferred stock": (
        "Extract preferred-stock dividends only when explicitly presented "
        "in the Income Statement. Do not use ordinary equity distributions."
    ),
    "dividends - member capital": (
        "Extract member-capital distributions only when explicitly "
        "presented in the Income Statement. Do not use movements from "
        "the Statement of Changes in Equity."
    ),
    "adjustment to retained earnings": (
        "Extract a retained-earnings adjustment only when explicitly "
        "presented in the Income Statement. Do not pull profit "
        "appropriations or equity movement lines from the Statement "
        "of Changes in Equity."
    ),
    "number of employees": (
        "Extract year-end closing employee headcount. Do not substitute "
        "average employees or full-time equivalents when closing headcount "
        "is available. If only an average or FTE measure is disclosed, "
        "return N/A rather than treating it as closing headcount."
    ),
    "exported sales": (
        "Extract export sales only when the report separately quantifies "
        "sales to customers outside the reporting entity's domestic market. "
        "Do not estimate export sales from geographic segment percentages."
    ),
    "capitalised interest": (
        "Extract borrowing costs capitalised into qualifying assets during "
        "the reporting period only when a separate amount is disclosed. "
        "Do not use total interest expense or the closing balance of "
        "capitalised borrowing costs."
    ),
}


def _normalize_variable(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def is_calculated_metric(metric: Dict[str, Any]) -> bool:
    """Return True when a template row is calculated downstream."""

    formula = metric.get("formula")
    has_formula = formula is not None and str(formula).strip().casefold() not in {
        "",
        "none",
        "null",
    }
    return has_formula or (
        _normalize_variable(metric.get("variable")) in CALCULATED_METRIC_NAMES
    )


def get_metric_additional_rules(metric: Dict[str, Any]) -> str:
    """Resolve Additional Rules from the template for one metric."""

    if is_calculated_metric(metric):
        return ""

    explicit_rules = metric.get("additional_rules")
    if explicit_rules:
        return str(explicit_rules).strip()

    remarks = metric.get("remarks")
    if remarks:
        return str(remarks).strip()

    if metric.get("worksheet") == "Income_Statement":
        key = _normalize_variable(metric.get("variable"))
        return INCOME_STATEMENT_ADDITIONAL_RULES.get(key, "")

    return ""


def apply_template_additional_rules(
    metrics: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return metric dictionaries with template Additional Rules attached."""

    result = []
    for metric in metrics:
        item = dict(metric)
        item["additional_rules"] = get_metric_additional_rules(item)
        result.append(item)
    return result
~~~

### Template behaviour

- The node calls get_metric_additional_rules for every metric.
- Formula-driven metrics receive no Additional Rules and are skipped by RAG.
- A template-provided additional_rules value takes precedence over the defaults.
- The existing remarks field is accepted as a fallback, so the current Metric TypedDict does not need to change immediately.
- For non-Income Statement worksheets, provide additional_rules on the metric row when a metric-specific instruction is required.

---

## 3. RAG recovery node

File: nodes/rag_recovery.py

This node retrieves chunks for each non-calculated metric and extracts the value using the generic recovery prompt plus that metric's Description and Additional Rules.

~~~python
"""RAG recovery node for template-driven financial metric extraction."""

from typing import Any, Dict, List, Optional
from uuid import uuid4
import json
import logging
import math
import os
import re

from langchain_community.vectorstores import Chroma
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
from templates.creditlens_additional_rules import (
    get_metric_additional_rules,
    is_calculated_metric,
)


logger = logging.getLogger(__name__)

TEST_SHEET: Optional[str] = None
MAX_MEMORY_MESSAGES = 8

_CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
_COMPANY_SECTION_START_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _normalize(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _page_text(page: Dict[str, Any]) -> str:
    return (
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _page_number(page: Dict[str, Any]) -> int:
    value = page.get("page_number")
    if value is None:
        value = page.get("page")
    return _safe_int(value)


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        _COMPANY_STATEMENT_RE.search(head)
        and not _CONSOLIDATED_RE.search(head)
    )


def _filter_consolidated_pages(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Prefer consolidated statements and notes when they are available."""

    has_consolidated = any(
        _CONSOLIDATED_RE.search(_page_text(page)[:1500])
        for page in pages
    )
    if not has_consolidated:
        return pages

    filtered = []
    in_company_section = False

    for page in pages:
        text = _page_text(page)
        head = text[:1500]

        if (
            _COMPANY_SECTION_START_RE.search(head)
            and not _CONSOLIDATED_RE.search(head)
        ):
            in_company_section = True

        if in_company_section or _is_company_statement(text):
            continue

        filtered.append(page)

    return filtered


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


def _build_inmemory_index(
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
        text = _page_text(page).strip()
        if not text or _is_company_statement(text):
            continue

        metadata = {
            "page_number": _page_number(page),
            "categories": str(page.get("categories") or ""),
        }
        documents.extend(
            splitter.create_documents([text], metadatas=[metadata])
        )

    if not documents:
        return None

    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        ids=[f"rag_chunk_{index:06d}" for index in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_retrieval_query(
    metric: Dict[str, Any],
    additional_rules: str,
) -> str:
    """Use both the metric Description and Additional Rules for retrieval."""

    variable = str(metric.get("variable") or "")
    worksheet = str(metric.get("worksheet") or "").replace("_", " ")
    description = str(metric.get("description") or "")

    return "\n".join(
        part
        for part in (
            f"Metric: {variable}",
            f"Worksheet: {worksheet}",
            f"Metric description: {description}",
            f"Metric additional rules: {additional_rules}",
        )
        if part.strip()
    )


def _retrieve_context(
    vectorstore: Chroma,
    query: str,
    top_k: int,
) -> List[Document]:
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    retrieved = retriever.invoke(query)

    unique_docs = []
    seen = set()

    for doc in retrieved:
        page_number = _safe_int(
            (doc.metadata or {}).get("page_number")
        )
        text = (doc.page_content or "").strip()
        key = (page_number, text)
        if text and key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    return unique_docs


def _format_context(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[PDF page {doc.metadata.get('page_number', '?')}]\n"
        f"{doc.page_content}"
        for doc in docs
    )


def _is_source_text_grounded(
    source_text: str,
    page_number: int,
    docs: List[Document],
) -> bool:
    """Require the quoted evidence in a retrieved chunk on that page."""

    source = _normalize(source_text)
    if not source:
        return False

    for doc in docs:
        doc_page = _safe_int(
            (doc.metadata or {}).get("page_number")
        )
        if (
            doc_page == page_number
            and source in _normalize(doc.page_content)
        ):
            return True

    return False


def _apply_match(
    *,
    metric: Dict[str, Any],
    match: Any,
    years: List[Optional[int]],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    retrieved_docs: List[Document],
    source_link: str,
) -> bool:
    if (
        _normalize(getattr(match, "worksheet", ""))
        != _normalize(metric.get("worksheet"))
        or _normalize(getattr(match, "variable", ""))
        != _normalize(metric.get("variable"))
    ):
        return False

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )
    if _normalize(answer) in {"", "n/a", "na", "none"}:
        return False

    match_year = getattr(match, "year", None)
    if match_year is None and len(years) == 1:
        match_year = years[0]
    if match_year not in answers_by_year:
        return False

    page_number = _safe_int(
        getattr(match, "page_number", -1)
    )
    retrieved_pages = {
        _safe_int((doc.metadata or {}).get("page_number"))
        for doc in retrieved_docs
    }
    if page_number < 0 or page_number not in retrieved_pages:
        return False

    source_text = str(getattr(match, "source_text", "") or "").strip()
    source_fields = [
        str(value).strip()
        for value in (getattr(match, "source_fields", None) or [])
        if str(value).strip()
    ]
    if not source_fields or not _is_source_text_grounded(
        source_text,
        page_number,
        retrieved_docs,
    ):
        return False

    try:
        confidence = float(getattr(match, "confidence", 0.0) or 0.0)
        if not math.isfinite(confidence):
            confidence = 0.0
        confidence = min(max(confidence, 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.0

    for item in answers_by_year[match_year]:
        if (
            _normalize(item.get("worksheet"))
            == _normalize(metric.get("worksheet"))
            and _normalize(item.get("variable"))
            == _normalize(metric.get("variable"))
        ):
            if item.get("answer") != "N/A":
                return False

            item.update({
                "answer": answer,
                "confidence": confidence,
                "page_number": page_number,
                "source_fields": source_fields,
                "formula": (
                    metric.get("formula")
                    or getattr(match, "formula", None)
                ),
                "source_heading": getattr(
                    match,
                    "source_heading",
                    None,
                ),
                "source_text": source_text,
                "source_link": build_hyperlink(
                    page_number,
                    source_link,
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": [
                    {
                        "page_number": _safe_int(
                            (doc.metadata or {}).get("page_number")
                        ),
                        "content": doc.page_content,
                    }
                    for doc in retrieved_docs
                ],
            })
            return True

    return False


def _remember_metric(
    memory: InMemoryChatMessageHistory,
    metric: Dict[str, Any],
    years: List[Optional[int]],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
) -> None:
    """Store accepted metric results for later metric calls in this run."""

    worksheet = metric.get("worksheet")
    variable = metric.get("variable")
    remembered = []

    for year in years:
        for item in answers_by_year.get(year, []):
            if (
                _normalize(item.get("worksheet")) == _normalize(worksheet)
                and _normalize(item.get("variable")) == _normalize(variable)
                and item.get("answer") != "N/A"
            ):
                remembered.append({
                    "year": year,
                    "answer": item.get("answer"),
                    "source_fields": item.get("source_fields") or [],
                    "page_number": item.get("page_number"),
                })

    memory.add_message(
        HumanMessage(
            content=f"Metric processed: {worksheet} / {variable}"
        )
    )
    memory.add_message(
        AIMessage(
            content=json.dumps(
                remembered or [{"result": "No supported value found"}],
                ensure_ascii=False,
            )
        )
    )


def _empty_result(
    metrics: List[Dict[str, Any]],
    errors: List[str],
) -> Dict[str, Any]:
    answers = [_empty_answer(metric) for metric in metrics]
    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": {},
        "years": [],
        "errors": errors,
        "use_rag": False,
    }


def rag_recovery(state: FinancialGraphState) -> dict:
    """Retrieve evidence chunks and extract all non-calculated template metrics."""

    all_metrics = list(state.get("excel_data", []) or [])
    errors = list(state.get("errors", []) or [])
    metrics = [
        metric for metric in all_metrics
        if not TEST_SHEET or metric.get("worksheet") == TEST_SHEET
    ]

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: (_page_number(page), _page_text(page)),
    )
    selected_pages = _filter_consolidated_pages(selected_pages)

    if not metrics:
        return _empty_result([], errors)

    if not selected_pages:
        return _empty_result(
            metrics,
            errors + ["RAG recovery skipped: no selected pages were supplied."],
        )

    years = detect_years(selected_pages) or [None]
    answers_by_year: Dict[Any, List[Dict[str, Any]]] = {
        year: [_empty_answer(metric) for metric in metrics]
        for year in years
    }

    extractable_metrics = [
        metric for metric in metrics
        if not is_calculated_metric(metric)
    ]
    if not extractable_metrics:
        latest_year = years[0]
        answers = answers_by_year.get(latest_year, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    settings = get_settings()
    source_link = (
        settings.sharepoint_link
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
        vectorstore = _build_inmemory_index(
            pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=max(int(settings.rag_chunk_size), 500),
            chunk_overlap=max(int(settings.rag_chunk_overlap), 0),
        )
        if vectorstore is None:
            return _empty_result(
                metrics,
                errors + ["RAG recovery failed: no text chunks were indexed."],
            )

        llm = create_llm(
            azure_deployment=settings.rag_llm_model,
            top_p=1.0,
        )
        try:
            llm = llm.bind(temperature=0.0, seed=42)
        except Exception:
            llm = llm.bind(temperature=0.0)

        structured_llm = (
            llm.with_structured_output(MultiYearExtractionResponse)
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )
    except Exception as exc:
        logger.exception("RAG recovery initialisation failed")
        return _empty_result(
            metrics,
            errors + [f"RAG recovery initialisation failed: {exc}"],
        )

    retrieve_k = max(
        int(settings.rag_similarity_top_k)
        * max(int(getattr(settings, "rag_retrieve_multiplier", 1)), 1),
        1,
    )
    memory = InMemoryChatMessageHistory()

    for metric in extractable_metrics:
        worksheet = str(metric.get("worksheet") or "")
        variable = str(metric.get("variable") or "")
        description = str(metric.get("description") or "")
        additional_rules = get_metric_additional_rules(metric)

        query = _build_retrieval_query(metric, additional_rules)

        try:
            retrieved_docs = _retrieve_context(
                vectorstore,
                query,
                retrieve_k,
            )
            context = _format_context(retrieved_docs)

            prompt = build_rag_recovery_user_prompt(
                worksheet=worksheet,
                variable=variable,
                description=description,
                additional_rules=additional_rules,
                years=years,
                context=context,
                formula=metric.get("formula"),
            )

            memory_messages = memory.messages[-MAX_MEMORY_MESSAGES:]
            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                *memory_messages,
                HumanMessage(content=prompt),
            ]
            response: MultiYearExtractionResponse = structured_llm.invoke(
                messages
            )
            errors.extend(response.errors or [])

            accepted = 0
            for match in response.answers or []:
                if _apply_match(
                    metric=metric,
                    match=match,
                    years=years,
                    answers_by_year=answers_by_year,
                    retrieved_docs=retrieved_docs,
                    source_link=source_link,
                ):
                    accepted += 1

            _remember_metric(
                memory,
                metric,
                years,
                answers_by_year,
            )

            logger.info(
                "RAG metric complete: worksheet=%s variable=%s "
                "retrieved_chunks=%s accepted_years=%s",
                worksheet,
                variable,
                len(retrieved_docs),
                accepted,
            )
        except Exception as exc:
            errors.append(
                f"RAG recovery failed for {worksheet}.{variable}: {exc}"
            )
            logger.exception(
                "RAG recovery failed for %s.%s",
                worksheet,
                variable,
            )

    latest_year = years[0]
    latest_answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": latest_answers,
        "answers": latest_answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": vectorstore._collection.name,
    }
~~~

---

## 4. Template and graph-state integration

The current graph state can remain unchanged because the template helper reads the existing remarks field as a fallback. Each metric in excel_data should retain these fields:

~~~python
{
    "worksheet": "Income_Statement",
    "variable": "Salaries",
    "description": "Employee salary and wage expense.",
    "formula": None,
    "remarks": None,
    "additional_rules": None,
    "row_id": 12,
}
~~~

When the workbook/template loader is under your control, store the metric-level instructions in an Additional Rules column and expose it as additional_rules in excel_data. Otherwise, the defaults in creditlens_additional_rules.py are applied automatically.

The current user_prompt.py does not need to be called by this node. The recovery prompt is built directly for one metric so the Description and Additional Rules cannot be omitted from retrieval or extraction.

## 5. Runtime behaviour and validation

- The node builds one in-memory Chroma collection from selected PDF pages.
- For every non-calculated metric, retrieval contains the variable name, worksheet, Description, and Additional Rules.
- The same Description and Additional Rules are sent to the LLM with the retrieved chunks.
- Only source text found in a retrieved chunk on the cited page is accepted.
- The answer year must match one of the requested years.
- Unsupported answers remain N/A.
- Previously accepted values and source lines are held in InMemoryChatMessageHistory and passed into subsequent metric calls.
- Only the most recent eight history messages are supplied to each call to keep the prompt bounded.
- Formula-driven rows remain N/A with their template formula preserved.
- No Income Statement subtotal, residual, or reconciliation is calculated in this node. The downstream calculation engine remains responsible for formula rows.

## 6. Configuration

The node uses the existing RAG settings in config.py:

~~~python
rag_llm_model = "gpt-5.4"
rag_embedding_model = "text-embedding-3-large"
rag_similarity_top_k = 12
rag_chunk_size = 2000
rag_chunk_overlap = 200
rag_retrieve_multiplier = 1
~~~

The implementation does not require CrossEncoder or the previous hybrid reranking configuration. Those settings may remain in config.py, but this node does not use them.

## 7. Important notes

1. Memory is session-local to one call of rag_recovery. It is not durable memory and does not persist between reports.
2. Description and Additional Rules are both required inputs to retrieval. Keep them meaningful and specific in the workbook template.
3. A formula in the template, or a known calculated Income Statement subtotal, prevents RAG extraction for that row.
4. Do not add worksheet-wide rule dictionaries back into rag_recovery_prompt.py. Put metric-level rules in the template.
5. Run the node against a small report first. Review answer, source_fields, source_text, page_number, and retrieved_chunks before enabling it for all worksheets.
6. Validate package versions, Azure deployment names, and the page-number convention used by your PDF page-selection node in the target Databricks environment before production use.
