# Financial Spreading – Node-by-node timing (Databricks)

Use these cells in the test notebooks to run each node individually and measure where time is spent.

## Model A (`model_A_financial_spreading_test.py`)
Order: template → parser → language → select_pages → connect_llm → answer_questions → confidence_refinement → excel

```python
import time
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.select_pages import select_pages
from nodes.connect_llm import connect_llm
from nodes.answer_questions import answer_questions
from nodes.confidence_refinement import confidence_refinement
from nodes.create_excel_output import create_excel_output

state = {
    "excel_path": file_path,
    "pdf_source": pdf_source,
    "output_path": output_path,
    "pdf_file_name": pdf_file_name,
}
print("Initial state ready")
```

```python
start = time.time()
update = read_creditlens_template(state)
state.update(update)
print(f"read_creditlens_template: {time.time()-start:.1f}s")
print("excel_data rows:", len(state.get("excel_data", [])))
```

```python
start = time.time()
update = annual_report_parser(state)
state.update(update)
print(f"annual_report_parser: {time.time()-start:.1f}s")
print("pdf_pages:", len(state.get("pdf_pages", [])))
```

```python
start = time.time()
update = source_language(state)
state.update(update)
print(f"source_language: {time.time()-start:.1f}s")
print("language:", state.get("source_language"))
```

```python
start = time.time()
update = select_pages(state)
state.update(update)
print(f"select_pages: {time.time()-start:.1f}s")
print("selected_pages:", len(state.get("selected_pages", [])))
```

```python
start = time.time()
update = connect_llm(state)
state.update(update)
print(f"connect_llm: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = answer_questions(state)
state.update(update)
print(f"answer_questions: {time.time()-start:.1f}s")
print("answers:", len(state.get("answers", [])))
```

```python
start = time.time()
update = confidence_refinement(state)
state.update(update)
print(f"confidence_refinement: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = create_excel_output(state)
state.update(update)
print(f"create_excel_output: {time.time()-start:.1f}s")
print("Done. Final state keys:", list(state.keys()))
```

---

## Model B (`financial_spreading_test.ipynb.py`)
Order: template → parser → language → select_pages → connect_llm → answer_questions → **rag_recovery** → confidence_refinement → excel

```python
import time
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.select_pages import select_pages
from nodes.connect_llm import connect_llm
from nodes.answer_questions import answer_questions
from nodes.rag_recovery import rag_recovery
from nodes.confidence_refinement import confidence_refinement
from nodes.create_excel_output import create_excel_output

state = {
    "excel_path": file_path,
    "pdf_source": pdf_source,
    "output_path": output_path,
    "pdf_file_name": pdf_file_name,
}
print("Initial state ready")
```

```python
start = time.time()
update = read_creditlens_template(state)
state.update(update)
print(f"read_creditlens_template: {time.time()-start:.1f}s")
print("excel_data rows:", len(state.get("excel_data", [])))
```

```python
start = time.time()
update = annual_report_parser(state)
state.update(update)
print(f"annual_report_parser: {time.time()-start:.1f}s")
print("pdf_pages:", len(state.get("pdf_pages", [])))
```

```python
start = time.time()
update = source_language(state)
state.update(update)
print(f"source_language: {time.time()-start:.1f}s")
print("language:", state.get("source_language"))
```

```python
start = time.time()
update = select_pages(state)
state.update(update)
print(f"select_pages: {time.time()-start:.1f}s")
print("selected_pages:", len(state.get("selected_pages", [])))
```

```python
start = time.time()
update = connect_llm(state)
state.update(update)
print(f"connect_llm: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = answer_questions(state)
state.update(update)
print(f"answer_questions: {time.time()-start:.1f}s")
print("answers:", len(state.get("answers", [])))
```

```python
start = time.time()
update = rag_recovery(state)
state.update(update)
print(f"rag_recovery: {time.time()-start:.1f}s")
print("use_rag:", state.get("use_rag"))
print("answers after recovery:", len(state.get("answers", [])))
```

```python
start = time.time()
update = confidence_refinement(state)
state.update(update)
print(f"confidence_refinement: {time.time()-start:.1f}s")
```

```python
start = time.time()
update = create_excel_output(state)
state.update(update)
print(f"create_excel_output: {time.time()-start:.1f}s")
print("Done. Final state keys:", list(state.keys()))
```
