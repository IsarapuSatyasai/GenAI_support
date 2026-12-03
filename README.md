# Financial Spreading – Model A vs Model B

| Model | Flow after `connect_llm` |
|-------|---------------------------|
| Model A | `answer_questions` → `confidence_refinement` |
| Model B | `rag_recovery` → `confidence_refinement` |

## 1. prompts/system_prompt.py

```python
SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs.

## Non-negotiable rules:

1. Extract values for every comparative year present. Return one answer object per metric per year.
2. Prefer consolidated financial statements when available. Use only consolidated figures and consolidated notes when they exist.
3. Do not invent numbers. If a clear match cannot be found, return "N/A".
4. Return numeric answers exactly as they appear, including thousand separators. Apply only the sign convention.
5. Always provide page_number, source_heading and source_text.
6. Always produce an answer for every template variable.
   If not found: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
7. Do not assign the same value to multiple unrelated metrics.
8. Prefer the face of the primary consolidated statements over note breakdowns when both exist. When multiple similar lines exist, prefer the one that appears in the main statement and most closely matches the metric name.
9. Apply the same logic to any annual report and any worksheet.

## How to use the template:

For every variable you will receive:
- Variable name
- Description
- Formula (if any)

Follow the Description exactly. It defines the meaning of the metric, what to include or exclude, and any special handling.
If a Formula is present, return N/A for the answer and leave the formula field as given. Do not overwrite formula-driven rows.
If no line in the document satisfies the variable as defined by its Description, return N/A. Do not fill a variable with a loosely related number.

## Allocation principles (apply when the Description requires it):

- One reported amount is allocated to at most one template variable.
- Prefer a clear, separately disclosed line over any residual calculation.
- Use a residual only when specific components have already been allocated elsewhere and a true remainder exists. Record the residual in the formula field using only the numeric amounts as printed (e.g. "X - Y - Z").
- Numbered sub-lines are filled only from separately captioned lines on the face of the primary statement. Never split one total into sub-lines and never use segment or disaggregation tables from the notes for these lines.
- Working-capital movements in the cash flow statement are never income-statement values.
- Exceptional or non-recurring items are filled only when the report explicitly labels an amount as such.
- Template subtotals are calculated by the template. Prefer N/A over copying a reported subtotal into a component variable.
- Absence is a valid answer.

## Output format:
Return a single JSON object matching the ExtractionResponse schema. Do not add anything outside the JSON object.
"""
```

## 2. prompts/user_prompt.py

```python
def get_user_prompt(metrics: list) -> str:
    lines = []
    active_worksheet = ""
    for item in metrics:
        if item.get("worksheet") != active_worksheet:
            active_worksheet = item.get("worksheet", "")
            lines.append(f"\nTable: {active_worksheet}")

        parts = [f"Variable: '{item.get('variable', '')}'"]
        if item.get("description"):
            parts.append(f"Description: {item['description']}")
        if item.get("formula"):
            parts.append(f"Formula: {item['formula']} (leave for calculation engine)")

        lines.append("- " + " | ".join(parts))

    return "\n".join(lines)
```

## 3. prompts/rag_recovery_prompt.py

```python
RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst extracting structured financial data from annual report PDFs using only the retrieved document context.

## Non-negotiable rules:

1. Extract values for every comparative year present. Return one answer object per metric per year.
2. Prefer consolidated financial statements when available. Use only consolidated figures and consolidated notes when they exist.
3. Do not invent numbers. If a clear match cannot be found, return "N/A".
4. Return numeric answers exactly as they appear, including thousand separators. Apply only the sign convention.
5. Always provide page_number, source_heading and source_text.
6. Always produce an answer for every template variable.
   If not found: answer = "N/A", confidence = 0.0, page_number = -1, source_fields = [], formula = null, source_heading = null, source_text = null.
7. Do not assign the same value to multiple unrelated metrics.
8. Prefer the face of the primary consolidated statements over note breakdowns when both exist. When multiple similar lines exist, prefer the one that appears in the main statement and most closely matches the metric name.
9. Apply the same logic to any annual report and any worksheet.

## How to use the template:

Follow the Description exactly. It defines the meaning of the metric, what to include or exclude, and any special handling.
If a Formula is present, return N/A for the answer and leave the formula field as given. Do not overwrite formula-driven rows.
If no line in the document satisfies the variable as defined by its Description, return N/A. Do not fill a variable with a loosely related number.

## Allocation principles (apply when the Description requires it):

- One reported amount is allocated to at most one template variable.
- Prefer a clear, separately disclosed line over any residual calculation.
- Use a residual only when specific components have already been allocated elsewhere and a true remainder exists. Record the residual in the formula field using only the numeric amounts as printed (e.g. "X - Y - Z").
- Numbered sub-lines are filled only from separately captioned lines on the face of the primary statement. Never split one total into sub-lines and never use segment or disaggregation tables from the notes for these lines.
- Working-capital movements in the cash flow statement are never income-statement values.
- Exceptional or non-recurring items are filled only when the report explicitly labels an amount as such.
- Template subtotals are calculated by the template. Prefer N/A over copying a reported subtotal into a component variable.
- Absence is a valid answer.

## Output format:
Return a single JSON object matching the ExtractionResponse schema. Do not add anything outside the JSON object.
"""

RAG_VALIDATION_SYSTEM_PROMPT = """\
You validate whether retrieved context supports a specific financial metric.

Reply with this JSON only:
{
  "supported": true or false,
  "reason": "one short sentence"
}

Return true only if the context contains a clear line that matches the metric according to its Description.
Return false if the match is weak, forced, or only a total/subtotal is present for a more specific metric.
"""

def build_rag_recovery_user_prompt(user_prompt: str, years: list, context: str) -> str:
    return (
        f"Extract the following variables:\n{user_prompt}\n\n"
        f"Return one answer object for each year in: {years}.\n"
        "Follow the Description of each variable.\n"
        "Return N/A only when the context does not contain a clear matching line.\n"
        "Do not reuse the same number across unrelated metrics.\n\n"
        f"Document context:\n{context}"
    )

def build_validation_prompt(variable: str, description: str, context: str) -> str:
    return (
        f"Metric: {variable}\n"
        f"Description: {description or 'N/A'}\n\n"
        f"Context:\n{context}\n\n"
        "Does this context contain a clear line that matches this metric according to its Description?"
    )
```

## 4. graph/graph_workflow_model_A.py

```python
def build_graph():
    workflow = StateGraph(FinancialGraphState)

    workflow.add_node("read_creditlens_template", read_creditlens_template)
    workflow.add_node("annual_report_parser", annual_report_parser)
    workflow.add_node("source_language", source_language)
    workflow.add_node("select_pages", select_pages)
    workflow.add_node("connect_llm", connect_llm)
    workflow.add_node("answer_questions", answer_questions)
    workflow.add_node("confidence_refinement", confidence_refinement)
    workflow.add_node("create_excel_output", create_excel_output)

    workflow.add_edge(START, "read_creditlens_template")
    workflow.add_edge("read_creditlens_template", "annual_report_parser")
    workflow.add_edge("annual_report_parser", "source_language")
    workflow.add_edge("source_language", "select_pages")
    workflow.add_edge("select_pages", "connect_llm")
    workflow.add_edge("connect_llm", "answer_questions")
    workflow.add_edge("answer_questions", "confidence_refinement")
    workflow.add_edge("confidence_refinement", "create_excel_output")
    workflow.add_edge("create_excel_output", END)

    return workflow.compile()
```

## 5. graph/graph_workflow_model_B.py

```python
def build_graph():
    workflow = StateGraph(FinancialGraphState)

    workflow.add_node("read_creditlens_template", read_creditlens_template)
    workflow.add_node("annual_report_parser", annual_report_parser)
    workflow.add_node("source_language", source_language)
    workflow.add_node("select_pages", select_pages)
    workflow.add_node("connect_llm", connect_llm)
    workflow.add_node("rag_recovery", rag_recovery)
    workflow.add_node("confidence_refinement", confidence_refinement)
    workflow.add_node("create_excel_output", create_excel_output)

    workflow.add_edge(START, "read_creditlens_template")
    workflow.add_edge("read_creditlens_template", "annual_report_parser")
    workflow.add_edge("annual_report_parser", "source_language")
    workflow.add_edge("source_language", "select_pages")
    workflow.add_edge("select_pages", "connect_llm")
    workflow.add_edge("connect_llm", "rag_recovery")
    workflow.add_edge("rag_recovery", "confidence_refinement")
    workflow.add_edge("confidence_refinement", "create_excel_output")
    workflow.add_edge("create_excel_output", END)

    return workflow.compile()
```

## 6. nodes/rag_recovery.py (extracts all metrics)

```python
def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = state.get("excel_data", [])
    selected_pages = state.get("selected_pages", [])
    errors = list(state.get("errors", []))

    selected_pages = sorted(
        selected_pages,
        key=lambda p: p.get("page_number", 0),
        reverse=True
    )

    if not selected_pages:
        return {"errors": errors + ["rag_recovery skipped: no selected_pages"]}

    years = state.get("years") or [None]

    answers_by_year = {}
    for year in years:
        answers_by_year[year] = [
            {
                "worksheet": m.get("worksheet"),
                "variable": m.get("variable"),
                "answer": "N/A",
                "confidence": 0.0,
                "page_number": -1,
                "source_fields": [],
                "formula": m.get("formula"),
                "source_heading": None,
                "source_text": None,
            }
            for m in excel_data
        ]

    to_extract = [m for m in excel_data if not _has_formula(m)]

    if not to_extract:
        latest = years[0] if years else None
        return {
            "answers": answers_by_year.get(latest, []),
            "answers_by_year": answers_by_year,
            "use_rag": False,
        }

    settings = get_settings()
    chunk_size = settings.rag_chunk_size
    chunk_overlap = settings.rag_chunk_overlap
    top_k = settings.rag_similarity_top_k
    page_char_limit = getattr(settings, "rag_page_char_limit", 2500)
    do_rerank = getattr(settings, "rag_rerank_enabled", True)
    rerank_top_n = settings.rag_rerank_top_n
    rerank_model = settings.rag_rerank_model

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
            return {"errors": errors + ["rag_recovery: failed to build index"]}
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    except Exception as exc:
        return {"errors": errors + [f"Failed to build index: {exc}"]}

    llm = create_llm(
        azure_deployment=settings.rag_llm_model,
        top_p=settings.llm_top_p,
    )
    structured_llm = (
        llm.with_structured_output(MultiYearExtractionResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )
    validation_llm = (
        llm.with_structured_output(ValidationResponse)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=2)
    )

    assigned_values = defaultdict(set)

    for m in to_extract:
        var = m.get("variable")
        desc = m.get("description") or ""
        query_parts = [var]
        if desc:
            query_parts.append(desc)
        query = " ".join(query_parts)

        user_metrics = [{
            "worksheet": m.get("worksheet"),
            "variable": var,
            "description": desc,
            "formula": m.get("formula"),
        }]
        user_prompt = get_user_prompt(user_metrics)

        try:
            docs = retriever.invoke(query)
            if do_rerank:
                docs = _rerank(docs, query, rerank_model, rerank_top_n)

            context = "\n\n".join(
                f"[Page {d.metadata.get('page_number', '?')}]\n{d.page_content}"
                for d in docs
            )

            val_messages = [
                SystemMessage(content=RAG_VALIDATION_SYSTEM_PROMPT),
                HumanMessage(content=build_validation_prompt(var, desc, context)),
            ]
            val_result = validation_llm.invoke(val_messages)
            if not val_result.supported:
                continue

            messages = [
                SystemMessage(content=RAG_RECOVERY_SYSTEM_PROMPT),
                HumanMessage(content=build_rag_recovery_user_prompt(user_prompt, years, context)),
            ]
            response = structured_llm.invoke(messages)

            for match in response.answers:
                match_var = match.variable
                year = getattr(match, "year", None) or years[0]
                if not match_var:
                    continue

                raw_answer = str(match.answer or "").strip()
                if raw_answer.upper() in ("N/A", "NA", ""):
                    continue

                norm_val = _normalize_value(raw_answer)
                if norm_val and norm_val in assigned_values[year]:
                    continue

                for item in answers_by_year.get(year, []):
                    if item.get("variable") == match_var and item.get("answer") == "N/A":
                        item["answer"] = raw_answer
                        item["confidence"] = match.confidence or 0.65
                        item["source_fields"] = match.source_fields or []
                        item["source_text"] = match.source_text or ""
                        item["page_number"] = getattr(match, "page_number", -1)
                        item["source_link"] = "RAG"
                        item["rag_extracted"] = "Yes"
                        if norm_val:
                            assigned_values[year].add(norm_val)
                        break

        except Exception as exc:
            errors.append(f"rag_recovery metric '{var}' error: {exc}")

    latest = years[0] if years else None
    answers = answers_by_year.get(latest, [])

    return {
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [y for y in years if y is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }
```
