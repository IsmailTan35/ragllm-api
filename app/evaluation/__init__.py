"""Evaluation: datasets, search and answer quality metrics, saved runs.

Modules:
- `dataset`  : validates JSONL lines and converts them to the common question format (pure).
- `metrics`  : Hit@K, MRR, nDCG, recall, percentiles and the aggregate summary (pure).
- `checks`   : rule-based answer checks: number/code, citation, abstention, language (pure).
- `judge`    : LLM judge (correctness and faithfulness to the context).
- `compare`  : comparison of two runs (pure).
- `matrix`   : expands and validates experiment matrix configurations (pure).
- `report`   : Markdown report generation (pure).
- `store`    : database access.
- `runner`   : executes a question/run; background queue.

"Pure" modules need no database or network; the unit tests (`tests/unit/test_evaluation_*.py`) cover them.
"""
