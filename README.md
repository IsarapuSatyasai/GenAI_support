### ANSWER QUESTION NODE
```python

"""Node: Answer Questions using LLM.

Iterates over each Excel row and extracts the corresponding financial
data point from the PDF context and added source hyperlink.
"""


import ast
import operator
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from graph.graph_state import FinancialGraphState
from prompts.system_prompt import SYSTEM_PROMPT
from prompts.user_prompt import get_user_prompt
from models import MultiYearExtractionResponse
from config import get_settings


TEST_WORKSHEET = None
BATCH_SIZE = 20
MAX_WORKERS = 4
RETRY_PASSES = 1


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def build_hyperlink(
    page_number: Optional[int],
    source_link: str,
) -> str:
    if page_number is not None and page_number != -1 and source_link:
        return (
            f'=HYPERLINK("{source_link}#page={page_number}", '
            f'"Page {page_number}")'
        )
    return "N/A"


_DASH_ONLY = re.compile(r"^[\-\u2010-\u2015\u2212]+$")
_MINUS_NUMBER = re.compile(
    r"^[\-\u2010-\u2015\u2212]\s*(\d[\d,.]*)$"
)


def normalize_answer_sign(value: Any) -> Any:
    """Convert negative numbers to parentheses and dash-only values to zero."""
    if not isinstance(value, str):
        return value

    text = value.strip()

    if _DASH_ONLY.fullmatch(text):
        return "0"

    match = _MINUS_NUMBER.fullmatch(text)
    if match:
        return f"({match.group(1)})"

    return text


def normalize_answer_signs(
    answers: List[Any],
    errors: List[str],
) -> None:
    changed = 0

    for answer in answers:
        new_value = normalize_answer_sign(answer.answer)

        if new_value != answer.answer:
            answer.answer = new_value
            changed += 1

    if changed:
        errors.append(
            f"Sign normalisation applied to {changed} answers"
        )


def detect_years(
    selected_pages: List[Dict[str, Any]],
) -> List[int]:
    candidates = Counter()

    year_patterns = [
        (
            r"(?:december|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
            r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
            r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?)\s+"
            r"\d{1,2},?\s*(20[1-3]\d)"
        ),
        (
            r"(?:^|\s)(?:\d{1,2}[/-]\d{1,2}[/-]|"
            r"20[1-3]\d[/-]\d{1,2}[/-])(20[1-3]\d)"
        ),
        r"(?:years?|period)\s+ended\s+(20[1-3]\d)",
        r"(?:as\s+(?:at|of))\s+(20[1-3]\d)",
        r"\b(20[1-3]\d)\b",
    ]

    financial_context = [
        "balance sheet",
        "income statement",
        "cash flow",
        "statement of",
        "financial",
        "assets",
        "liabilities",
        "revenue",
        "net income",
        "total assets",
        "summary",
        "creditlens",
        "rabodet",
        "statement date",
    ]

    ignore_context = [
        "prepared:",
        "prepared ",
        "printed:",
        "print date",
        "generated:",
        "generated ",
        "exported:",
        "exported ",
    ]

    for page in selected_pages:
        page_text = page.get("text", "") or ""
        lower = page_text.lower()

        if not any(term in lower for term in financial_context):
            continue

        for pattern in year_patterns:
            for match in re.finditer(
                pattern,
                page_text,
                re.IGNORECASE,
            ):
                year = int(match.group(1))

                if not 2010 <= year <= 2035:
                    continue

                start = max(0, match.start() - 40)
                end = min(len(lower), match.end() + 10)
                nearby = lower[start:end]

                if any(term in nearby for term in ignore_context):
                    continue

                candidates[year] += 1

    if not candidates:
        return []

    top_years = [
        year for year, _ in candidates.most_common(2)
    ]

    return sorted(top_years, reverse=True)


def _make_batches(
    metrics: List[Dict[str, Any]],
    size: int,
) -> List[List[Dict[str, Any]]]:
    """Split metrics into batches without mixing worksheets."""
    by_worksheet: Dict[str, List[Dict[str, Any]]] = {}

    for metric in metrics:
        worksheet = metric.get("worksheet")
        by_worksheet.setdefault(worksheet, []).append(metric)

    batches = []

    for items in by_worksheet.values():
        for index in range(0, len(items), size):
            batches.append(items[index:index + size])

    return batches


def _answer_rank(answer: Any) -> tuple:
    """Prefer extracted values over N/A, then higher confidence."""
    found = (
        str(answer.answer).strip().upper()
        not in ("N/A", "NA", "", "NONE")
    )

    try:
        confidence = float(answer.confidence or 0)
    except (TypeError, ValueError):
        confidence = 0.0

    return found, confidence


def extract_in_batches(
    structured_llm: Any,
    shared_prefix: str,
    metrics: List[Dict[str, Any]],
    years: List[Optional[int]],
    errors: List[str],
) -> List[Any]:
    """Extract metrics in parallel batches and retry missing variables."""
    by_key = {
        (
            _norm(metric.get("worksheet")),
            _norm(metric.get("variable")),
        ): metric
        for metric in metrics
    }

    variable_counts = Counter(
        _norm(metric.get("variable"))
        for metric in metrics
    )

    by_variable = {
        _norm(metric.get("variable")): metric
        for metric in metrics
        if variable_counts[_norm(metric.get("variable"))] == 1
    }

    year_filter = years != [None]
    expected_years = years if year_filter else [None]

    best: Dict[tuple, Any] = {}
    dropped = 0

    def run_batch(batch):
        content = (
            shared_prefix
            + "Please extract the following variables:\n"
            + get_user_prompt(batch)
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=content),
        ]

        return structured_llm.invoke(messages)

    def collect(batch, future):
        nonlocal dropped

        try:
            response: MultiYearExtractionResponse = future.result()
        except Exception as exc:
            errors.append(
                f"Batch extraction error "
                f"({batch[0].get('worksheet')}, "
                f"{len(batch)} metrics): {exc}"
            )
            return

        errors.extend(response.errors or [])

        for answer in response.answers or []:
            metric = (
                by_key.get(
                    (
                        _norm(answer.worksheet),
                        _norm(answer.variable),
                    )
                )
                or by_variable.get(_norm(answer.variable))
            )

            if metric is None:
                dropped += 1
                continue

            if year_filter and answer.year not in years:
                continue

            answer.worksheet = metric["worksheet"]
            answer.variable = metric["variable"]

            key = (
                _norm(answer.worksheet),
                _norm(answer.variable),
                answer.year if year_filter else None,
            )

            if (
                key not in best
                or _answer_rank(answer) > _answer_rank(best[key])
            ):
                best[key] = answer

    pending = _make_batches(metrics, BATCH_SIZE)
    cache_warm = False

    for attempt in range(RETRY_PASSES + 1):
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            if not cache_warm and len(pending) > 1:
                first = pending[0]
                future = pool.submit(run_batch, first)
                collect(first, future)
                pending = pending[1:]

            cache_warm = True

            futures = {
                pool.submit(run_batch, batch): batch
                for batch in pending
            }

            for future in as_completed(futures):
                collect(futures[future], future)

        missing = [
            metric
            for metric in metrics
            if any(
                (
                    _norm(metric.get("worksheet")),
                    _norm(metric.get("variable")),
                    year,
                ) not in best
                for year in expected_years
            )
        ]

        if not missing or attempt == RETRY_PASSES:
            if missing:
                errors.append(
                    f"{len(missing)} variables still not returned "
                    f"after {RETRY_PASSES} retry pass(es)"
                )
            break

        errors.append(
            f"Retry pass {attempt + 1}: "
            f"re-requesting {len(missing)} unreturned variables"
        )

        pending = _make_batches(missing, BATCH_SIZE)

    if dropped:
        errors.append(
            f"Dropped {dropped} answers for variables not in the template"
        )

    return list(best.values())


_FORMULA_ALLOWED = re.compile(r"^[\d\s,.+\-*/()]+$")


def evaluate_numeric_formula(
    formula: Optional[str],
) -> Optional[float]:
    """Safely evaluate formulas containing only numeric arithmetic."""
    if not formula or not isinstance(formula, str):
        return None

    expression = formula.strip()

    if (
        not _FORMULA_ALLOWED.fullmatch(expression)
        or not re.search(r"[+\-*/]", expression.lstrip("-"))
    ):
        return None

    expression = re.sub(
        r"(?<=\d),(?=\d{3}(?!\d))",
        "",
        expression,
    )

    if "," in expression:
        return None

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant) and isinstance(
            node.value,
            (int, float),
        ):
            return float(node.value)

        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](
                evaluate(node.left),
                evaluate(node.right),
            )

        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op,
            (ast.USub, ast.UAdd),
        ):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value

        raise ValueError("Unsupported expression")

    try:
        return evaluate(ast.parse(expression, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None


def format_like_source(value: float, formula: str) -> str:
    decimals = max(
        (len(decimal) for decimal in re.findall(
            r"\.(\d+)",
            formula,
        )),
        default=0,
    )

    return f"{value:,.{decimals}f}"


def recompute_formula_answers(
    answers: List[Any],
    errors: List[str],
) -> None:
    """Recompute numeric formulas instead of relying on LLM arithmetic."""
    for answer in answers:
        value = evaluate_numeric_formula(
            getattr(answer, "formula", None)
        )

        if value is None:
            continue

        bracketed = (
            str(answer.answer).strip().startswith("(")
            or value < 0
        )

        computed = format_like_source(
            abs(value),
            answer.formula,
        )

        if bracketed:
            computed = f"({computed})"

        if computed != str(answer.answer).strip():
            errors.append(
                f"Formula recomputed for '{answer.variable.strip()}' "
                f"({answer.year}): "
                f"LLM answer {answer.answer} -> {computed} "
                f"from '{answer.formula}'"
            )

            answer.answer = computed


def _signed_number(value: Any) -> Optional[float]:
    text = str(value).strip().replace(",", "")
    negative = text.startswith("(") and text.endswith(")")

    try:
        number = float(text.strip("()"))
    except (TypeError, ValueError):
        return None

    return -number if negative else number


def compute_income_statement_subtotals(
    answers: List[Any],
    excel_data: List[Dict[str, Any]],
    errors: List[str],
) -> None:
    """Calculate Income Statement subtotal rows in template order."""
    rows = sorted(
        (
            metric for metric in excel_data
            if metric.get("worksheet") == "Income_Statement"
        ),
        key=lambda metric: metric.get("row_id") or 0,
    )

    nibe = _norm("NET INCOME BEFORE EXTRAORDINARIES")

    def is_subtotal(metric):
        return (
            bool(str(metric.get("formula") or "").strip())
            or _norm(metric["variable"]) == nibe
        )

    by_key = {
        (_norm(answer.variable), answer.year): answer
        for answer in answers
        if answer.worksheet == "Income_Statement"
    }

    years = {
        answer.year
        for answer in answers
        if answer.worksheet == "Income_Statement"
    }

    for year in years:
        running = 0.0
        section = 0.0
        section_count = 0
        cumulative = True

        for metric in rows:
            answer = by_key.get(
                (_norm(metric["variable"]), year)
            )

            if not is_subtotal(metric):
                number = (
                    _signed_number(answer.answer)
                    if answer is not None
                    else None
                )

                if number is not None:
                    section += number
                    section_count += 1

                continue

            value = (running if cumulative else 0.0) + section

            if answer is not None and (cumulative or section_count):
                if value < 0:
                    answer.answer = f"({abs(value):,.0f})"
                else:
                    answer.answer = f"{value:,.0f}"

                answer.formula = "calculated subtotal"

                errors.append(
                    f"{metric['variable'].strip()} "
                    f"({year}) calculated: {answer.answer}"
                )

            if cumulative:
                running = value

            section = 0.0
            section_count = 0

            if _norm(metric["variable"]) == "net income":
                cumulative = False


def align_answers_to_template(
    excel_data: List[Dict[str, Any]],
    extracted_answers: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Preserve every template metric and fill missing answers with N/A."""
    valid_keys = {
        (metric["worksheet"], metric["variable"])
        for metric in excel_data
    }

    answer_map = {
        (answer["worksheet"], answer["variable"]): answer
        for answer in extracted_answers
        if (
            answer.get("worksheet"),
            answer.get("variable"),
        ) in valid_keys
    }

    final = []

    for metric in excel_data:
        key = (
            metric["worksheet"],
            metric["variable"],
        )

        answer = answer_map.get(key)

        if answer is None:
            answer = {
                "worksheet": metric["worksheet"],
                "variable": metric["variable"],
                "answer": "N/A",
                "confidence": 0.0,
                "page_number": -1,
                "source_fields": [],
                "formula": None,
                "source_link": "N/A",
                "source_heading": None,
                "source_text": None,
            }

        final.append(answer)

    return final


def answer_questions(
    state: FinancialGraphState,
) -> dict:
    """Standard non-RAG extraction workflow node."""
    excel_data = state.get("excel_data", [])
    errors = list(state.get("errors", []))
    selected_pages = state.get("selected_pages", [])

    selected_pages = sorted(
        selected_pages,
        key=lambda page: page.get("page_number", 0),
        reverse=True,
    )

    metrics = excel_data

    if TEST_WORKSHEET:
        metrics = [
            metric for metric in excel_data
            if metric.get("worksheet") == TEST_WORKSHEET
        ]

    if not selected_pages or not metrics:
        empty = align_answers_to_template(excel_data, [])

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "No metrics or pages selected."
            ],
        }

    years = detect_years(selected_pages)

    if not years:
        years = [None]

    llm = state.get("llm")

    if llm is None:
        raise ValueError(
            "LLM is missing from graph state."
        )

    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )
    )

    pdf_file_name = state.get("pdf_file_name", "")
    settings = get_settings()

    source_link = (
        settings.sharepoint_link
        + pdf_file_name.replace(" ", "%20")
    )

    full_context = "\n\n".join(
        (
            f"--- PDF Page "
            f"{page.get('page_number', index + 1)} ---\n"
            f"{page.get('text', '')}"
        )
        for index, page in enumerate(selected_pages)
    )

    if years != [None]:
        year_instruction = (
            f"Extract every variable only for these years: {years}. "
            "Do not include any other years. "
            "Return one answer object per variable per year. "
            "Include the year field on every answer. "
            "Return numeric answers with the thousand separators "
            "as printed and apply the sign convention of the system prompt."
        )
    else:
        year_instruction = (
            "Extract the most recent period available."
        )

    shared_prefix = (
        f"Document context:\n{full_context}\n\n"
        f"{year_instruction}\n\n"
        "Use only the supplied document context. "
        "For page_number, return the physical PDF page number "
        "shown in the context header.\n\n"
    )

    try:
        extracted = extract_in_batches(
            structured_llm,
            shared_prefix,
            metrics,
            years,
            errors,
        )

        recompute_formula_answers(extracted, errors)
        normalize_answer_signs(extracted, errors)

        compute_income_statement_subtotals(
            extracted,
            excel_data,
            errors,
        )

        answers_by_year = defaultdict(list)

        for answer in extracted:
            if years != [None] and answer.year not in years:
                continue

            answer.source_link = build_hyperlink(
                answer.page_number,
                source_link,
            )

            year_key = (
                answer.year
                if answer.year is not None
                else years[0]
            )

            answers_by_year[year_key].append(
                answer.model_dump()
            )

        aligned_by_year = {}

        for year, year_answers in answers_by_year.items():
            aligned_by_year[year] = align_answers_to_template(
                excel_data,
                year_answers,
            )

        latest = (
            years[0]
            if years and years[0] is not None
            else next(iter(aligned_by_year), None)
        )

        latest_answers = aligned_by_year.get(
            latest,
            align_answers_to_template(excel_data, []),
        )

        return {
            "years": [
                year for year in years
                if year is not None
            ],
            "answers_by_year": aligned_by_year,
            "original_answers": latest_answers,
            "answers": latest_answers,
            "errors": errors,
        }

    except Exception as exc:
        errors.append(
            f"Bulk LLM extraction error: {exc}"
        )

        empty = align_answers_to_template(excel_data, [])

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors,
        }


```
