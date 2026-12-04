### RAG RECOVERY PROMPT

```python
from typing import Optional

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs
for a CreditLens / RaboDet-style template.

Use ONLY the supplied document context. Do not invent, extrapolate, or use external knowledge.

## Consolidated only
- Prefer consolidated statements and consolidated notes.
- Ignore parent / company / standalone figures when consolidated figures exist in the context.

## How to use each template metric
For every variable you receive: Variable name and Description.
1. Read the Variable name, its Description, and the Worksheet rules together.
2. When the Description is detailed, follow what it includes and excludes.
3. When the Description is blank, generic (e.g. "As above...", "Where appropriate change the account title..."), or narrower than standard IFRS/GAAP reporting, rely on the Variable name and the Worksheet rules to identify the right consolidated line item.
4. Allow common financial synonyms only when the accounting meaning matches. Never take a total or neighboring row when a specific component is requested.
5. If no line clearly matches → "N/A".

## One amount → one metric
- Never assign the same non-zero reported amount to more than one template variable for the same year.
- Review the already-extracted values provided in the user prompt; if a number was already assigned to another variable for that year, do not reuse it.

## Core extraction rules
1. One answer object per metric per comparative year in the context.
2. Prefer the face of the primary consolidated statements over notes when both satisfy the metric; use notes when a breakdown is not shown on the face.
3. Always return an answer for every requested variable:
   - Found: answer, confidence, page_number, source_fields, source_heading, source_text.
   - Not found or unclear: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
4. Never force a match. Narrative statements that no item, impairment, or provision occurred (with no table line) must be returned as "N/A", not "0".
5. Respect year columns, units (e.g. thousands), and full row labels. Do not rescale printed amounts.
6. Use parentheses for negative numbers, e.g. "(1,234)". Never use a minus sign. A dash on an existing financial statement line means "0".

## Output
Return a single JSON object matching the MultiYearExtractionResponse schema.
No text outside the JSON.
For found values set page_number, source_heading, source_text (exact row + figures + year), and source_fields (report line name used).
"""

INCOME_STATEMENT_RULES = """\
## Worksheet rules (Income Statement)
- Strict sign enforcement (override cash-flow or note formatting):
  - Every cost, expense, loss, salary, pension cost, share-based compensation (equity-settled or cash-settled), other labour cost, lease payment, general cost, depreciation, amortisation, impairment, interest paid, and tax MUST be wrapped in parentheses, e.g. "(34,786)", even if extracted from a Cash Flow Statement or note table where expenses are printed as positive numbers.
  - Revenue, income, gains, and interest received are positive.
- Gross revenue & multi-slot lines (Net Sales 1/2/3, Cost of Goods Sold 1/2/3):
  - Prefer gross operating revenue (e.g. "Revenue", "Non-interest revenue") over net revenue whenever direct costs are reported separately on the face.
  - Ignore boilerplate "As above if there is more than one product line or division". Fill slot 1 from the primary gross line; fill slot 2/3 whenever the face has a separately captioned additional revenue or direct-cost line (e.g. "Non-interest revenue" → Net Sales 1; "Costs of goods sold" → Cost of Goods Sold 1; a second direct-cost line such as "Costs incurred from financial institutions" → Cost of Goods Sold 2). Leave unused slots "N/A".
  - Never put finance/interest income or operating expenses (labour, general costs, D&A) into Net Sales 2/3 or Cost of Goods Sold 2/3.
- Operating expenses & residual General Costs:
  - Always extract subcontracted/third-party contractor costs (e.g. "Contractor costs", subcontracted work) into "3rd Party Svc's (Sub-Contr Work)" and short-term/low-value operating lease expenses into "Operating Lease payments" from their respective notes.
  - For "General Costs", take total "Other operating expenses" NET of any components belonging to separate template rows (specifically contractor/3rd-party services and operating lease payments) so nothing is double-counted or omitted.
  - Do not extract balance-sheet trade-receivable loss-allowance movements into "Operational Provisions - cash" unless a dedicated operating provision line appears on the P&L.
- Employee benefits & labour split (never absorb pension into Other Labour Costs):
  - "Salaries": pure "Salaries and wages" line from the employee benefits note.
  - "Pension Costs & Empl Benefit - cash": actual recognized pension expense for the reporting year (e.g. "Pension costs - defined contribution plans") from the employee benefits note—never forward-looking "expected contributions".
  - "Pension Costs & Empl Benefit - non-cash": only if a separate non-cash pension/defined-benefit expense is disclosed; never post share-based compensation here; otherwise "N/A".
  - "Share Options & Assoc Costs - non-cash": equity-settled share-based compensation expense only, formatted in parentheses e.g. "(34,786)".
  - "Other Labour Costs": social security charges plus any remaining non-pension, non-equity-settled employee benefit costs (e.g. cash-settled share-based compensation) from the employee benefits note. NEVER use the combined face line "Social securities and pension costs" because pension belongs in "Pension Costs & Empl Benefit - cash", and NEVER use Management/Supervisory Board remuneration disclosures.
- Depreciation vs. Amortisation:
  - Never use a combined "Amortization and depreciation" face line for "Depreciation" when "Amortization" is extracted separately.
  - "Depreciation" = PPE depreciation + Right-of-Use (ROU) asset depreciation (from the cash flow statement or PPE/Lease notes), in parentheses; "Amortization" = intangible asset amortization only, in parentheses.
- Finance income netting & Other financial results split (do not use net face subtotal):
  - "Interest Received - cash" / "Interest Paid - cash": operating interest income and interest expense from the face or cash flow statement.
  - "Income from Other Finan Assets - cash": net cash finance income from central/commercial banks or other financial assets (i.e. "Finance income" minus "Finance expense" when reported separately from operating Interest income/expense). Do not use minor discretionary dividends already included in "Other Income".
  - "Income from Other Finan Assets - non-cash": ONLY the non-cash fair-value re-measurement gain/loss on financial assets (e.g. "Other financial assets at FVPL") from the "Other financial results" note—NEVER extract the net "Other financial results" face subtotal and NEVER put bank interest income here.
  - "Extraordinary Losses - cash": non-operating derivative/financial-liability fair-value re-measurement losses (e.g. "Derivative liabilities" fair-value loss in the "Other financial results" note).
  - "Forex Gains" / "Forex Losses": extract the primary net exchange gain or loss line from the "Other financial results" note (e.g. "Exchange (losses)/gains")—do not extract isolated currency-translation text snippets if a consolidated FX line exists in the note table.
- Taxes, below-the-line & memo items:
  - Split "Income Tax - cash" (current income tax expense) and "Income Tax - non-cash" (deferred income tax expense) from the income tax note, both in parentheses.
  - "Adjustment to Retained Earnings": leave "N/A" unless an explicit P&L-to-retained-earnings adjustment is disclosed; do not pull generic Statement of Changes in Equity "Adjustments".
  - "Number of Employees": extract year-end total headcount (look in the workforce/headcount per office/region table, NOT average headcount and NOT FTEs) unless the Description specifically asks for average or FTE.
  - Leave calculated subtotal rows ("GROSS INCOME", "Sustainable EBITDA", "EBITDA", "EBIT", "EBT", "NET INCOME BEFORE EXTRAORDINARIES", "NET INCOME", "DIVIDENDS AND ADJUSTMENTS") as "N/A".
"""

_WORKSHEET_RULES = {
    "Income_Statement": INCOME_STATEMENT_RULES,

    "Fixed_and_NonCurrent_Assets": """\
## Worksheet rules (Fixed & Non-Current Assets)
- Extract net carrying amounts as at year-end from the Consolidated Balance Sheet (non-current assets) and corresponding notes.
- Weak/generic descriptions:
  - "Other" (Intangibles): non-goodwill intangible assets such as software, capitalized development costs, licenses, or customer relationships.
  - "Other Tangible Assets": tangible fixed assets not spread in Land/Buildings/Plant & Equipment, including right-of-use (ROU) assets if no dedicated lease-asset row exists.
  - "Other Long Term Financial Assets": non-current financial assets, long-term investments, equity investments (FVOCI/FVTPL), security deposits, and non-current contract/financial receivables.
  - "Prepayment for Fixed Assets": advance payments or deposits for property, plant, equipment, or intangibles.
- Do not reuse a total non-current assets line across component rows.""",

    "Current_Assets": """\
## Worksheet rules (Current Assets)
- Extract year-end carrying amounts from the Consolidated Balance Sheet (current assets) and corresponding notes.
- Weak/generic descriptions:
  - "Other Receivables": non-trade receivables such as receivables from financial institutions, merchants, VAT/other taxes, or accrued income.
  - "Tax refund": current income tax assets / current tax receivables expected within 12 months.
  - "Provision/Revaluation of Inventory (-)": inventory obsolescence/write-down allowance shown in parentheses; return "N/A" if no inventory exists.
  - "Other Curr Ass. not elsewhere classified": prepaid expenses, contract assets, and other current assets not already spread in cash, inventory, or receivables.""",

    "Net_Worth": """\
## Worksheet rules (Net Worth / Equity)
- Extract year-end balances from the Consolidated Balance Sheet (equity section) and Statement of Changes in Equity.
- Weak/generic descriptions:
  - "Other Reserves": statutory, legal, currency translation, hedging, or fair-value (OCI) reserves not already placed in Share Premium, Revaluation Reserve, or Retained Earnings.
  - "Revaluation Reserve": non-distributable reserve from asset revaluations or FVOCI revaluation.
  - "Member Capital": cooperative member capital only; return "N/A" for standard share corporations.
- Keep share capital, share premium, reserves, retained earnings, treasury shares, and non-controlling interests distinct. Format negative equity items (e.g. treasury shares, accumulated deficit, negative OCI reserve) in parentheses.""",

    "Other_Risk_Bearing_Capital": """\
## Worksheet rules (Other Risk-Bearing Capital)
- Extract only subordinated debt, perpetual/hybrid capital, or quasi-equity instruments that explicitly qualify as risk-bearing capital.
- For "Other Hybrid Capital", look for the debt/hybrid component of convertible or subordinated instruments not already spread under Convertibles. Return "N/A" if none exist.""",

    "Provisions": """\
## Worksheet rules (Provisions)
- Extract year-end non-current and current provisions (and deferred tax liabilities if requested by a dedicated row) from the Balance Sheet and provisions notes.
- Weak/generic descriptions:
  - "Other Operational Provisions": provisions arising from core operations (e.g. warranties, chargeback/merchant potential liability, onerous contracts, employee benefit obligations).
  - "Other Non-Operational Provisions": provisions outside core operations (e.g. legal/litigation, restructuring, tax disputes, decommissioning).""",

    "Long_Term_Liabilities": """\
## Worksheet rules (Long-Term Liabilities)
- Extract year-end non-current liabilities from the Consolidated Balance Sheet and debt/lease maturity notes.
- Weak/generic descriptions:
  - "Convertibles": non-current convertible bonds, convertible notes, or convertible loans; return "N/A" if none exist.
  - "Lease Obligations - LT Portion": non-current lease liabilities (IFRS 16 / finance leases).
  - "Other Long Term Debt": non-current interest-bearing borrowings, bonds, or notes not owed to banks.
  - "Non-interest Bearing Liabilities": other non-current operating or financial payables that do not carry interest (e.g. non-current deferred revenue, contract liabilities, or other non-current payables).""",

    "Current_Liabilities": """\
## Worksheet rules (Current Liabilities)
- Extract year-end current liabilities from the Consolidated Balance Sheet and notes.
- Weak/generic descriptions:
  - "Bank Overdraft" vs "Overdraft - Other Banks": only use "Bank Overdraft" for Rabobank overdrafts; map general bank overdrafts to "Overdraft - Other Banks" (or "N/A" if none).
  - "Current Portion ... Debt" / "Lease Obligations - Current Portion": the portion of long-term borrowings or IFRS 16 lease liabilities due within 12 months.
  - "Other Current Liabilities": current liabilities not already spread in payables, taxes, or short-term debt (e.g. accrued expenses, payables to merchants/financial institutions, deferred revenue, payroll/social security payables).""",

    "Off_Balance_Sheet_Liabilities": """\
## Worksheet rules (Off-Balance Sheet Liabilities)
- Extract commitments, guarantees, contingencies, and off-balance-sheet lease/purchase obligations from the Commitments and Contingencies notes.
- For "OW Other Contingent Liabilities", extract quantified legal, tax, regulatory, or guarantee contingencies not already spread in another row; return "N/A" if unquantified or none exist.""",

    "report_metadata": """\
## Worksheet rules (Report Metadata)
- Extract metadata from the cover page, table of contents, auditor's report, or Basis of Preparation note:
  - "company_name": full legal entity name (e.g. "Adyen N.V.").
  - "Statement Date": fiscal period end date (e.g. "31-12-2024" or "December 31, 2024").
  - "Months Covered": "12" for a full-year annual report.
  - "Audit Mthd": audit opinion type from the Independent Auditor's Report (e.g. "Unqualified" / "Audited").
  - "Stmt Type": "Annual Report" or "Consolidated Financial Statements".
  - "Type": "Consolidated" (or "Comparative" if describing period structure).
  - "Status": always "Draft".
  - "Currency": 3-letter ISO currency code (e.g. "EUR", "USD").""",
}


def get_worksheet_rules(worksheet: str) -> str:
    return _WORKSHEET_RULES.get(worksheet or "", "")


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: list,
    context: str,
    worksheet: str = "",
    already_extracted: Optional[str] = None,
) -> str:
    valid_years = [y for y in (years or []) if y is not None]
    year_instruction = (
        f"Return one answer object for each year in: {valid_years}."
        if valid_years
        else "Extract the most recent period available."
    )
    rules_block = get_worksheet_rules(worksheet)
    rules_section = f"{rules_block}\n\n" if rules_block else ""
    used_block = (
        f"Already extracted in this worksheet (do not reuse these amounts):\n{already_extracted}\n\n"
        if already_extracted
        else ""
    )
    return (
        f"{rules_section}"
        f"Extract the following variable:\n{user_prompt}\n\n"
        f"{year_instruction}\n\n"
        f"{used_block}"
        f"Use only the document context below.\n\n"
        f"Document context:\n{context}"
    )
```

### RAG RECOVERY NODE

```python
from typing import Any, Dict, List, Optional, Tuple, Set
import logging
import os
import re
import unicodedata
from uuid import uuid4
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from config import get_settings
from prompts.user_prompt import get_user_prompt
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)
from models import MultiYearExtractionResponse
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)

logger = logging.getLogger(__name__)

TEST_SHEET = "Income_Statement"

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(
    r"(?<![\w])"
    r"(?:\(|)?"
    r"\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?"
    r"(?:\)|)?"
)
_TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2}"
    r")",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?|€\s*['']?000|\$\s*['']?000)\b",
    re.IGNORECASE,
)
_COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)
_CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)

_WORKSHEET_PRIMARY_TYPES = {
    "Income_Statement": ("income", "profit", "comprehensive income"),
    "Fixed_and_NonCurrent_Assets": ("financial position", "balance sheet"),
    "Current_Assets": ("financial position", "balance sheet"),
    "Net_Worth": ("financial position", "balance sheet", "changes in equity"),
    "Other_Risk_Bearing_Capital": ("financial position", "balance sheet"),
    "Provisions": ("financial position", "balance sheet"),
    "Long_Term_Liabilities": ("financial position", "balance sheet"),
    "Current_Liabilities": ("financial position", "balance sheet"),
    "Off_Balance_Sheet_Liabilities": (),
    "report_metadata": (),
}

_DOMAIN_TERMS = {
    "goodwill", "inventory", "inventories", "receivable", "receivables",
    "payable", "payables", "depreciation", "amortisation", "amortization",
    "impairment", "revenue", "turnover", "equity", "cash", "lease",
    "provision", "provisions", "deferred", "subsidiary", "subsidiaries",
    "intangible", "tangible", "liability", "liabilities", "dividend",
    "interest", "salaries", "wages", "pension", "share-based",
    "non-interest", "social", "security", "right-of-use", "headcount",
    "employees", "contractor", "subcontracted", "third-party", "bank",
    "central", "subordinated", "guarantee", "guarantees", "commitment",
    "commitments", "contingency", "contingencies", "borrowing", "borrowings",
    "currency", "auditor", "ifrs", "gaap",
}


def _normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))).strip().casefold()


def _normalize_amount_key(raw: str) -> str:
    s = str(raw or "").strip()
    if not s or s.upper() in {"N/A", "NA", "NONE"}:
        return ""
    neg = (s.startswith("(") and s.endswith(")")) or s.startswith("-")
    digits = re.sub(r"[^\d]", "", s)
    if not digits:
        return ""
    stripped = digits.lstrip("0")
    if not stripped:
        return ""
    return ("-" if neg else "") + stripped


def _signed_number(value: Any) -> Optional[float]:
    text = str(value or "").strip().replace(",", "")
    if not text or text.upper() in {"N/A", "NA", "NONE"}:
        return None
    negative = (text.startswith("(") and text.endswith(")")) or text.startswith("-")
    try:
        number = float(text.strip("()-"))
    except ValueError:
        return None
    return -number if negative else number


def _is_company_statement_text(text: str) -> bool:
    head = (text or "")[:1200]
    if _COMPANY_STATEMENT_RE.search(head):
        if _CONSOLIDATED_HINT_RE.search(head):
            return False
        return True
    return False


def _primary_statement_docs(pages: List[Dict[str, Any]]) -> List[Document]:
    title = re.compile(
        r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
        r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
        r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)|balance\s+sheets?)\b",
        re.IGNORECASE,
    )
    docs, seen = [], set()
    for page in pages:
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
        if _is_company_statement_text(text):
            continue
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        page_no = page.get("page_number") or page.get("page") or -1
        if (
            len(lines) < 2
            or not title.match(lines[0])
            or re.fullmatch(r"\d+", lines[1])
            or page_no in seen
        ):
            continue
        seen.add(page_no)
        docs.append(
            Document(
                page_content=text,
                metadata={"page_number": page_no, "is_primary": True, "is_company": False},
            )
        )
    return docs


def _primary_docs_for_worksheet(primary_docs: List[Document], worksheet: str) -> List[Document]:
    hints = _WORKSHEET_PRIMARY_TYPES.get(worksheet)
    if hints is None:
        return primary_docs
    if not hints:
        return []
    matched = []
    for doc in primary_docs:
        first_line = next(
            (ln.strip().lower() for ln in (doc.page_content or "").splitlines() if ln.strip()),
            "",
        )
        if any(h in first_line for h in hints):
            matched.append(doc)
    return matched


@lru_cache(maxsize=2)
def _reranker(model_name: str):
    return CrossEncoder(model_name)


def _has_formula(metric_meta: Dict[str, Any]) -> bool:
    formula = metric_meta.get("formula")
    return formula is not None and str(formula).strip() not in ("", "None", "null")


def _is_calculated_subtotal(metric_meta: Dict[str, Any]) -> bool:
    if metric_meta.get("worksheet") != "Income_Statement":
        return False
    return _has_formula(metric_meta) or (
        _normalize_name(metric_meta.get("variable")) == "net income before extraordinaries"
    )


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
    selected_pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
    docs = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    for page in selected_pages:
        text = page.get("text") or page.get("content") or page.get("page_content") or ""
        if not text.strip():
            continue
        if _is_company_statement_text(text):
            continue
        page_no = page.get("page_number") or page.get("page") or -1
        categories = page.get("categories") or []
        meta = {
            "page_number": page_no,
            "is_company": False,
            "categories": ",".join(categories)
            if isinstance(categories, list)
            else str(categories),
        }
        if len(text) <= page_char_limit:
            docs.append(Document(page_content=text, metadata=meta))
        else:
            docs.extend(splitter.create_documents([text], metadatas=[meta]))
    if not docs:
        return None
    return Chroma.from_documents(
        docs, embedding_model, collection_name=f"rag_recovery_{uuid4().hex}"
    )


def _label_terms(variable: str, description: str = "") -> List[str]:
    terms = []
    t = _normalize_text(variable)
    if t and t not in {"other", "type", "currency", "name"}:
        terms.append(t)
    desc = _normalize_text(description)
    if desc:
        for token in re.findall(r"[a-z][a-z\-/]{3,}", desc):
            if token in _DOMAIN_TERMS:
                terms.append(token)
    seen, out = set(), []
    for x in terms:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _build_retrieval_query(variable: str, worksheet: str, description: str) -> str:
    base = [variable or "", (worksheet or "").replace("_", " ")]
    extra = [t for t in _label_terms(variable, description) if t != _normalize_text(variable)][:4]
    return " ".join(p for p in base + extra if p).strip()


def _table_structure_score(text: str) -> float:
    if not text:
        return 0.0
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    numeric_lines = sum(1 for ln in lines if _NUMBER_RE.search(ln))
    multi_number_lines = sum(1 for ln in lines if len(_NUMBER_RE.findall(ln)) >= 2)
    year_hits = len(_YEAR_RE.findall(text))
    unit_hits = 1.0 if _UNIT_RE.search(text) else 0.0
    header_hits = 1.0 if _TABLE_HINT_RE.search(text) else 0.0
    density = numeric_lines / max(len(lines), 1)
    multi = multi_number_lines / max(len(lines), 1)
    score = (
        0.35 * min(density / 0.25, 1.0)
        + 0.25 * min(multi / 0.15, 1.0)
        + 0.20 * min(year_hits / 3.0, 1.0)
        + 0.10 * unit_hits
        + 0.10 * header_hits
    )
    return float(min(score, 1.0))


def _label_match_score(text: str, labels: List[str]) -> float:
    if not labels:
        return 0.0
    norm = _normalize_text(text)
    hits = sum(1 for lab in labels if lab and lab in norm)
    return min(hits / max(len(labels), 1), 1.0)


def _section_boost(doc: Document, worksheet: str) -> float:
    cats = _normalize_text(str((doc.metadata or {}).get("categories") or ""))
    ws = _normalize_text(worksheet or "")
    text_head = (doc.page_content or "")[:800]
    if _is_company_statement_text(doc.page_content or ""):
        return -0.5
    base = 0.15 if (doc.metadata.get("is_primary") or _CONSOLIDATED_HINT_RE.search(text_head)) else 0.0
    if "metadata" in ws and ("company_metadata" in cats or "auditor_report" in cats):
        return base + 0.15
    if "income" in ws and ("income_statement" in cats or "notes_income" in cats):
        return base + 0.12
    if "off_balance" in ws and ("notes_balance" in cats or "other_financial_notes" in cats):
        return base + 0.12
    if any(k in ws for k in ("asset", "current_assets", "fixed")) and (
        "balance_sheet" in cats or "notes_balance" in cats
    ):
        return base + 0.12
    if any(k in ws for k in ("liab", "provision", "worth", "equity", "capital")) and (
        "balance_sheet" in cats or "notes_balance" in cats or "changes_in_equity" in cats
    ):
        return base + 0.12
    return base


def _cross_encoder_scores(docs: List[Document], query: str, model_name: str) -> List[float]:
    if not docs:
        return []
    try:
        model = _reranker(model_name)
        pairs = [(query, d.page_content) for d in docs]
        scores = model.predict(pairs)
        return [float(s) for s in scores]
    except Exception:
        logger.exception("cross-encoder rerank failed; falling back to zeros")
        return [0.0] * len(docs)


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def rerank_financial_chunks(
    docs: List[Document],
    query: str,
    *,
    variable: str,
    description: str,
    worksheet: str,
    model_name: str,
    top_n: int,
    w_semantic: float = 0.45,
    w_table: float = 0.25,
    w_label: float = 0.20,
    w_section: float = 0.10,
) -> List[Document]:
    if not docs:
        return []

    docs = [d for d in docs if not _is_company_statement_text(d.page_content or "")]
    if not docs:
        return []

    labels = _label_terms(variable, description)
    semantic = _minmax(_cross_encoder_scores(docs, query, model_name))

    scored: List[Tuple[float, int, Document]] = []
    for i, doc in enumerate(docs):
        text = doc.page_content or ""
        final = (
            w_semantic * semantic[i]
            + w_table * _table_structure_score(text)
            + w_label * _label_match_score(text, labels)
            + w_section * _section_boost(doc, worksheet)
        )
        page_no = int((doc.metadata or {}).get("page_number") or 0)
        scored.append((final, page_no, doc))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [doc for _, __, doc in scored[:top_n]]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []
    for year, items in answers_by_year.items():
        entries = [
            f"{it['variable']}={it['answer']}"
            for it in items
            if it.get("worksheet") == worksheet
            and it.get("answer") not in (None, "", "N/A")
        ]
        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))
    return "\n".join(lines)


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    used_amounts: Dict[Tuple[Any, str], Set[str]],
    source_link: str,
) -> None:
    match_var = getattr(match, "variable", None)
    match_ws = getattr(match, "worksheet", None)
    year = getattr(match, "year", None)
    if year is None:
        year = years[0] if years else None

    if year not in answers_by_year:
        return
    if _normalize_name(match_var) != _normalize_name(metric.get("variable")):
        return
    if _normalize_name(match_ws) != _normalize_name(metric.get("worksheet")):
        return

    raw_answer = normalize_answer_sign(str(getattr(match, "answer", "") or "").strip())
    if str(raw_answer).upper() in ("N/A", "NA", "", "NONE"):
        return

    worksheet = metric.get("worksheet") or ""
    amount_key = _normalize_amount_key(str(raw_answer))
    if amount_key and worksheet != "report_metadata":
        used = used_amounts.setdefault((year, worksheet), set())
        if amount_key in used:
            return
        used.add(amount_key)

    try:
        confidence = float(getattr(match, "confidence", 0) or 0)
    except (TypeError, ValueError):
        confidence = 0.0

    page_number = getattr(match, "page_number", -1) or -1

    for item in answers_by_year[year]:
        if (
            _normalize_name(item.get("variable")) == _normalize_name(match_var)
            and _normalize_name(item.get("worksheet")) == _normalize_name(match_ws)
            and item.get("answer") == "N/A"
        ):
            item["answer"] = raw_answer
            item["confidence"] = confidence
            item["source_fields"] = list(getattr(match, "source_fields", None) or [])
            item["source_heading"] = getattr(match, "source_heading", None)
            item["source_text"] = getattr(match, "source_text", None) or ""
            item["page_number"] = page_number
            item["formula"] = metric.get("formula")
            item["source_link"] = build_hyperlink(page_number, source_link)
            item["rag_extracted"] = "Yes"
            item["retrieved_chunks"] = [
                {
                    "page_number": d.metadata.get("page_number", -1),
                    "content": d.page_content,
                }
                for d in retrieved_docs
            ]
            break


def _compute_income_statement_subtotals(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    excel_data: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    rows = sorted(
        (m for m in excel_data if m.get("worksheet") == "Income_Statement"),
        key=lambda m: m.get("row_id") or 0,
    )
    if not rows:
        return

    for year, items in answers_by_year.items():
        by_var = {
            _normalize_name(it.get("variable")): it
            for it in items
            if it.get("worksheet") == "Income_Statement"
        }
        running, section, section_count, cumulative = 0.0, 0.0, 0, True
        for m in rows:
            item = by_var.get(_normalize_name(m.get("variable")))
            if not _is_calculated_subtotal(m):
                number = _signed_number(item.get("answer")) if item is not None else None
                if number is not None:
                    section += number
                    section_count += 1
                continue
            value = (running if cumulative else 0.0) + section
            if item is not None and (cumulative or section_count):
                item["answer"] = f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"
                item["formula"] = "calculated subtotal"
                item["confidence"] = 1.0
                errors.append(f"{m['variable'].strip()} ({year}) calculated: {item['answer']}")
            if cumulative:
                running = value
            section, section_count = 0.0, 0
            if _normalize_name(m.get("variable")) == "net income":
                cumulative = False


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])
    selected_pages = list(state.get("selected_pages", []) or [])
    errors = list(state.get("errors", []) or [])

    if TEST_SHEET:
        excel_data = [m for m in excel_data if m.get("worksheet") == TEST_SHEET]

    if not selected_pages:
        empty = [_empty_answer(m) for m in excel_data]
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["rag_recovery skipped: no selected_pages"],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]
    answers_by_year: Dict[Any, List[Dict[str, Any]]] = {
        year: [_empty_answer(m) for m in excel_data] for year in years
    }
    used_amounts: Dict[Tuple[Any, str], Set[str]] = {}

    to_extract = [m for m in excel_data if not _is_calculated_subtotal(m)]
    if not to_extract:
        latest = years[0] if years else None
        answers = answers_by_year.get(latest, [])
        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [y for y in years if y is not None],
            "use_rag": False,
            "errors": errors,
        }

    settings = get_settings()
    source_link = settings.sharepoint_link + state.get("pdf_file_name", "").replace(" ", "%20")
    chunk_size = settings.rag_chunk_size
    chunk_overlap = settings.rag_chunk_overlap
    top_k = settings.rag_similarity_top_k
    page_char_limit = getattr(settings, "rag_page_char_limit", 4000)
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_top_n = settings.rag_rerank_top_n
    rerank_model = settings.rag_rerank_model
    retrieve_mult = max(int(getattr(settings, "rag_retrieve_multiplier", 1)), 1)
    retrieve_k = top_k * retrieve_mult

    w_semantic = float(getattr(settings, "rag_rerank_w_semantic", 0.45))
    w_table = float(getattr(settings, "rag_rerank_w_table", 0.25))
    w_label = float(getattr(settings, "rag_rerank_w_label", 0.20))
    w_section = float(getattr(settings, "rag_rerank_w_section", 0.10))

    try:
        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION", settings.azure_openai_api_version
            ),
        )
        vectorstore = _build_inmemory_index(
            selected_pages, embedding_model, chunk_size, chunk_overlap, page_char_limit
        )
        if vectorstore is None:
            return {
                "errors": errors + ["rag_recovery: failed to build index"],
                "use_rag": False,
            }
        retriever = vectorstore.as_retriever(search_kwargs={"k": retrieve_k})
    except Exception as exc:
        return {
            "errors": errors + [f"Failed to build index: {exc}"],
            "use_rag": False,
        }

    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=getattr(settings, "llm_top_p", 1.0),
    )
    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )

    primary_docs = _primary_statement_docs(selected_pages)

    for metric in to_extract:
        var = metric.get("variable")
        desc = metric.get("description") or ""
        worksheet = metric.get("worksheet") or ""
        query = _build_retrieval_query(var or "", worksheet, desc)

        user_metrics = [{
            "worksheet": worksheet,
            "variable": var,
            "description": desc,
            "formula": metric.get("formula"),
        }]
        user_prompt = get_user_prompt(user_metrics)

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = rerank_financial_chunks(
                    docs,
                    query,
                    variable=var or "",
                    description=desc,
                    worksheet=worksheet,
                    model_name=rerank_model,
                    top_n=rerank_top_n,
                    w_semantic=w_semantic,
                    w_table=w_table,
                    w_label=w_label,
                    w_section=w_section,
                )
            else:
                docs = [
                    d for d in docs[:rerank_top_n]
                    if not _is_company_statement_text(d.page_content or "")
                ]

            sheet_primary_docs = _primary_docs_for_worksheet(primary_docs, worksheet)
            sheet_primary_pages = {d.metadata["page_number"] for d in sheet_primary_docs}

            context_docs: List[Document] = list(sheet_primary_docs)
            seen = set()
            for doc in docs:
                if _is_company_statement_text(doc.page_content or ""):
                    continue
                key = (doc.metadata.get("page_number"), doc.page_content)
                if key[0] in sheet_primary_pages or key in seen:
                    continue
                context_docs.append(doc)
                seen.add(key)

            context = "\n\n".join(
                f"[Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
                for d in context_docs
            )
            already_extracted = _format_already_extracted(answers_by_year, worksheet)

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_rag_recovery_user_prompt(
                        user_prompt,
                        years,
                        context,
                        worksheet=worksheet,
                        already_extracted=already_extracted,
                    )
                ),
            ]
            response: MultiYearExtractionResponse = structured_llm.invoke(messages)
            errors.extend(response.errors or [])

            for match in response.answers or []:
                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    retrieved_docs=docs,
                    used_amounts=used_amounts,
                    source_link=source_link,
                )

        except Exception as exc:
            errors.append(f"rag_recovery metric '{var}' error: {exc}")
            logger.exception("rag_recovery failed for %s", var)

    _compute_income_statement_subtotals(answers_by_year, excel_data, errors)

    latest = years[0] if years else None
    answers = answers_by_year.get(latest, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [y for y in years if y is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```

### RAG RECOVERY PROMPT

```python
from typing import Optional

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs
for a CreditLens / RaboDet-style template.

Use ONLY the supplied document context. Do not invent, extrapolate, or use external knowledge.

## Consolidated only
- Prefer consolidated statements and consolidated notes.
- Ignore parent / company / standalone figures when consolidated figures exist in the context.

## How to use each template metric
For every variable you receive: Variable name and Description.
1. The Description is the source of truth. Read it fully before extracting.
2. Extract only what the Description includes; exclude what it excludes.
3. If Description and report wording differ, follow the Description’s meaning, not a superficial name match.
4. Allow common financial synonyms only when the Description is still satisfied. Never take a total or neighboring row when a specific component is requested.
5. If no line clearly satisfies the Description → "N/A".

## One amount → one metric
- Never assign the same non-zero reported amount to more than one template variable for the same year.
- Review the already-extracted values provided in the user prompt; if a number was already assigned to another variable for that year, do not reuse it.

## Core extraction rules
1. One answer object per metric per comparative year in the context.
2. Prefer the face of the primary consolidated statements over notes when both satisfy the Description; use notes when a breakdown is not shown on the face.
3. Always return an answer for every requested variable:
   - Found: answer, confidence, page_number, source_fields, source_heading, source_text.
   - Not found or unclear: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
4. Never force a match. Narrative statements that no item, impairment, or provision occurred (with no table line) must be returned as "N/A", not "0".
5. Respect year columns, units (e.g. thousands), and full row labels. Do not rescale printed amounts.
6. Use parentheses for negative numbers, e.g. "(1,234)". Never use a minus sign. A dash on an existing financial statement line means "0".

## Output
Return a single JSON object matching the MultiYearExtractionResponse schema.
No text outside the JSON.
For found values set page_number, source_heading, source_text (exact row + figures + year), and source_fields (report line name used).
"""

INCOME_STATEMENT_RULES = """\
## Worksheet rules (Income Statement)
- Sign convention: all costs, expenses, losses, salaries, pension, share-based compensation, other labour costs, general costs, depreciation, amortisation, impairments, interest paid, and taxes MUST be in parentheses, e.g. "(1,234)", even if printed positive in a note. Revenue, income, gains, and interest received are positive.
- Multi-slot lines (Net Sales 1/2/3, Cost of Goods Sold 1/2/3): fill slot 1 from the primary gross line; fill slot 2/3 when the face has a separately captioned additional revenue or direct-cost line (even if Description says "As above if there is more than one product line or division"). Examples: "Non-interest revenue" → Net Sales 1; "Costs of goods sold" → Cost of Goods Sold 1; a second direct-cost line such as "Costs incurred from financial institutions" → Cost of Goods Sold 2. Leave unused slots "N/A".
- Labour & pension: extract actual recognized employee-benefit note lines (never forward-looking expected contributions, never Management/Supervisory Board remuneration, and never post share-based compensation to pension).
- General costs & 3rd party services: extract subcontracted/third-party services and operating leases into their own rows when disclosed; do not double-count them in General Costs.
- Depreciation vs amortisation: never use a combined "Amortization and depreciation" face line for Depreciation when Amortization is extracted separately. Use the note split (including both PPE and right-of-use asset depreciation).
- Finance income / other financial assets: distinguish cash interest/finance income from non-cash fair-value/revaluation items in the finance-results note; do not use a net face subtotal when the note breaks out components.
- Employees: prefer year-end total headcount unless the Description asks for average or FTE.
"""

_WORKSHEET_RULES = {
    "Income_Statement": INCOME_STATEMENT_RULES,
    "Fixed_and_NonCurrent_Assets": """\
## Worksheet rules (Fixed & Non-Current Assets)
- Extract net carrying amounts as at year-end from the Consolidated Balance Sheet (non-current assets) or corresponding notes.
- Keep goodwill, intangibles, PPE, right-of-use assets, deferred tax assets, and long-term financial assets distinct.""",
    "Current_Assets": """\
## Worksheet rules (Current Assets)
- Extract year-end carrying amounts from the Consolidated Balance Sheet (current assets) or corresponding notes.
- Separate cash and cash equivalents, trade/other receivables, contract assets, inventories, and current tax assets.""",
    "Net_Worth": """\
## Worksheet rules (Net Worth / Equity)
- Extract year-end balances from the Consolidated Balance Sheet (equity section) and Statement of Changes in Equity.
- Keep share capital, share premium, reserves, retained earnings, treasury shares, and non-controlling interests distinct. Format negative equity items in parentheses.""",
    "Other_Risk_Bearing_Capital": """\
## Worksheet rules (Other Risk-Bearing Capital)
- Extract only subordinated debt, hybrid capital, or quasi-equity instruments that explicitly match the Description; return "N/A" if none exist.""",
    "Provisions": """\
## Worksheet rules (Provisions)
- Extract year-end non-current and current provisions (and deferred tax liabilities if requested by Description) from the Balance Sheet and provisions notes.""",
    "Long_Term_Liabilities": """\
## Worksheet rules (Long-Term Liabilities)
- Extract year-end non-current liabilities (borrowings, lease liabilities, bonds, other non-current payables) from the Balance Sheet and maturity notes.""",
    "Current_Liabilities": """\
## Worksheet rules (Current Liabilities)
- Extract year-end current liabilities (short-term debt, current lease liabilities, trade/merchant payables, current tax liabilities, accrued expenses) from the Balance Sheet and notes.""",
    "Off_Balance_Sheet_Liabilities": """\
## Worksheet rules (Off-Balance Sheet Liabilities)
- Extract commitments, guarantees, contingencies, and off-balance-sheet lease/purchase obligations from the Commitments and Contingencies notes.""",
    "report_metadata": """\
## Worksheet rules (Report Metadata)
- Extract entity name, reporting currency, units/scale, accounting standard, audit opinion, and fiscal year-end date from the cover, auditor report, or Basis of Preparation note.""",
}


def get_worksheet_rules(worksheet: str) -> str:
    return _WORKSHEET_RULES.get(worksheet or "", "")


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: list,
    context: str,
    worksheet: str = "",
    already_extracted: Optional[str] = None,
) -> str:
    valid_years = [y for y in (years or []) if y is not None]
    year_instruction = (
        f"Return one answer object for each year in: {valid_years}."
        if valid_years
        else "Extract the most recent period available."
    )
    rules_block = get_worksheet_rules(worksheet)
    rules_section = f"{rules_block}\n\n" if rules_block else ""
    used_block = (
        f"Already extracted in this worksheet (do not reuse these amounts):\n{already_extracted}\n\n"
        if already_extracted
        else ""
    )
    return (
        f"{rules_section}"
        f"Extract the following variable:\n{user_prompt}\n\n"
        f"{year_instruction}\n\n"
        f"{used_block}"
        f"Use only the document context below.\n\n"
        f"Document context:\n{context}"
    )
```

