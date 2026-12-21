# Replace Rule-Based Page Selection with LLM Page Selection

This guide explains how to replace the current rule-based PDF page selector with the existing LLM selector in the Financial Spreading RAG workflow.

**Target codebase:** [finance_extraction_data](https://github.com/IsarapuSatyasai/finance_extraction_data/tree/rag_v3)  
**Target branch:** `rag_v3`  
**Scope:** Change page selection and graph wiring only. Keep the existing RAG extraction, prompts, embeddings, Chroma index, and output generation unchanged.

## 1. Target workflow

Change the current sequence:

```text
read_creditlens_template
        ↓
annual_report_parser
        ↓
source_language
        ↓
select_pages
        ↓
connect_llm
        ↓
rag_recovery
```

To:

```text
read_creditlens_template
        ↓
annual_report_parser
        ↓
source_language
        ↓
connect_llm
        ↓
select_pages_llm
        ↓
rag_recovery
```

The LLM must be connected before `select_pages_llm`, because that node reads `state["llm"]`.

## 2. Update the graph

**File:** `src/core/graph/graph_workflow.py`

Replace the old import:

```python
from nodes.select_pages import select_pages
```

With:

```python
from nodes.select_pages_llm import select_pages_llm
```

Replace the old node registration:

```python
workflow.add_node("select_pages", select_pages)
```

With:

```python
workflow.add_node("select_pages_llm", select_pages_llm)
```

Update the edges so that LLM connection happens before page selection:

```python
workflow.add_edge("source_language", "connect_llm")
workflow.add_edge("connect_llm", "select_pages_llm")
workflow.add_edge("select_pages_llm", "rag_recovery")
```

Remove the old edges:

```python
workflow.add_edge("source_language", "select_pages")
workflow.add_edge("select_pages", "connect_llm")
workflow.add_edge("connect_llm", "rag_recovery")
```

Do not register or connect the old `select_pages` node in the production graph. Keep `select_pages.py` in the repository temporarily so the old implementation remains available for comparison and rollback.

## 3. Make the LLM selector compatible with RAG

**File:** `src/core/nodes/select_pages_llm.py`

The current experimental selector returns `llm_selected_pages`. The RAG node does not read that key. It reads:

```python
state.get("selected_pages", [])
```

Therefore, the LLM node must publish its selected pages under the existing `selected_pages` key.

### 3.1 Use the shared graph state

Replace the experimental state import:

```python
from graph.llm_page_selection_state import LLMPageSelectionState
```

With:

```python
from graph.graph_state import FinancialGraphState
```

Update the node signature:

```python
def select_pages_llm(state: FinancialGraphState) -> dict:
```

This keeps the node aligned with the state schema used by the main graph.

### 3.2 Preserve the complete PDF page text

The current node truncates page text for the LLM prompt and then also stores that truncated text in the selected page. That means RAG may receive only the first 12,000 characters of a selected page.

Keep a separate full-text value. When preparing each batch item, use:

```python
batch_content.append({
    "page_number": page_number,
    "text": page_text[:MAX_PAGE_CHARACTERS],
    "full_text": page_text,
    "page_record": page_record,
})
```

Use `text` for the page-selection prompt, but `full_text` for the selected page passed to RAG.

### 3.3 Keep the downstream page fields

When processing each returned decision, update the page record as follows:

```python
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
```

**Why keep `categories` and `matched_metrics`?** The existing RAG indexing and reranking code reads the generic `categories` field. The LLM-specific fields are useful for debugging, but they do not replace the generic fields expected downstream.

Keep the existing selection condition:

```python
if (
    decision.is_relevant
    and decision.confidence >= CONFIDENCE_THRESHOLD
):
    selected_pages.append(page_record)
```

### 3.4 Return the existing RAG state key

At the end of `select_pages_llm`, return:

```python
return {
    "selected_pages": selected_pages,
    "llm_page_decisions": page_decisions,
    "errors": list(state.get("errors", [])) + errors,
}
```

Also update the early-return cases (missing LLM, PDF pages, or template metrics) to return `selected_pages`, `llm_page_decisions`, and the combined `errors` key. Do not return only `llm_selection_errors`; the main graph uses `errors`.

## 4. Update the shared graph state

**File:** `src/core/graph/graph_state.py`

The state already contains `llm`, `pdf_pages`, `excel_data`, `selected_pages`, and `errors`. Add the diagnostic output from the LLM selector:

```python
llm_page_decisions: List[Dict[str, Any]]
```

No new `llm_selected_pages` field is required because `selected_pages` is the shared field consumed by RAG.

## 5. Confirm the RAG input remains unchanged

**File:** `src/core/nodes/rag_recovery.py`

Do not change the retrieval or extraction logic. It should continue to read:

```python
selected_pages = sorted(
    state.get("selected_pages", []) or [],
    key=lambda p: (
        _safe_int(
            p.get("page_number")
            if p.get("page_number") is not None
            else p.get("page"),
            0,
        ),
        p.get("text") or p.get("content") or p.get("page_content") or "",
    ),
)
```

The new selector must therefore supply each selected page with:
- `page_number`
- `text` or `page_content` (retain the full page text)
- `categories` (used as page metadata during indexing)

The remaining fields such as `selection_reason`, `matched_metrics`, and LLM confidence are diagnostic metadata.

## 6. Selection settings to review

**File:** `src/core/nodes/select_pages_llm.py`

The experimental node currently defines:

```python
BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 12000
CONFIDENCE_THRESHOLD = 0.70
```

Keep these values for the first integration test. Then evaluate them against a labelled set of annual reports.

- Increase `BATCH_SIZE` only after confirming that the model handles the larger prompt reliably.
- `MAX_PAGE_CHARACTERS` limits text sent to the page-selection LLM, not the full text retained for RAG.
- Tune `CONFIDENCE_THRESHOLD` based on missed relevant pages as well as irrelevant selections. A high threshold can reduce recall.
- Add retry handling for failed batches. A failed batch must be visible in `errors`; do not silently treat pages without decisions as irrelevant.

## 7. Test the integration

Run the selector with a state containing `llm`, `pdf_pages`, and `excel_data`. Check the following before running the full graph:

1. The node returns a non-empty `selected_pages` list for a report with relevant financial statements.
2. Selected page numbers match the original physical PDF page numbers.
3. Selected records contain the complete page text, not only the prompt-truncated text.
4. Each page contains generic `categories` and `matched_metrics` fields.
5. Batch failures and missing decisions are recorded in `errors`.
6. `rag_recovery` receives the selected pages and builds its index without changes to its input contract.

Then run the complete workflow and compare the LLM selector against the existing rule-based selector on the same reports. Review:
- Relevant pages missed by the LLM.
- Irrelevant pages selected by the LLM.
- Statement and note continuation pages.
- Consolidated versus standalone company statements.
- Downstream metric extraction accuracy and source-page correctness.

Evaluate recall carefully: a selector that returns fewer pages is not necessarily better if it drops supporting disclosures.

## 8. Files involved

| File | Action |
|---|---|
| `src/core/graph/graph_workflow.py` | Replace the old node import, registration, and edges. |
| `src/core/nodes/select_pages_llm.py` | Align state type, preserve full page text, populate compatible page metadata, and return `selected_pages`. |
| `src/core/graph/graph_state.py` | Add `llm_page_decisions`. |
| `src/core/nodes/rag_recovery.py` | No change; retain its existing `selected_pages` input. |
| `src/core/nodes/select_pages.py` | Leave in place for comparison and rollback; disconnect it from the production graph. |

### Source files

- [Graph workflow](https://github.com/IsarapuSatyasai/finance_extraction_data/blob/rag_v3/chain_GAILTU-FinancialSpreading/src/core/graph/graph_workflow.py)
- [LLM page selector](https://github.com/IsarapuSatyasai/finance_extraction_data/blob/rag_v3/chain_GAILTU-FinancialSpreading/src/core/nodes/select_pages_llm.py)
- [Shared graph state](https://github.com/IsarapuSatyasai/finance_extraction_data/blob/rag_v3/chain_GAILTU-FinancialSpreading/src/core/graph/graph_state.py)
- [RAG recovery node](https://github.com/IsarapuSatyasai/finance_extraction_data/blob/rag_v3/chain_GAILTU-FinancialSpreading/src/core/nodes/rag_recovery.py)
- [Existing rule-based selector](https://github.com/IsarapuSatyasai/finance_extraction_data/blob/rag_v3/chain_GAILTU-FinancialSpreading/src/core/nodes/select_pages.py)
