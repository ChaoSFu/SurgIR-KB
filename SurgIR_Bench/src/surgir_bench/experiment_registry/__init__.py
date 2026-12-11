"""SurgIR Experiment Registry: a read-only, re-runnable index of every experiment result in the project.

The registry never runs a model. It parses frozen evaluation artifacts (evaluation JSON, predictions, rankings, metrics
files) and the formal reports of every research phase through per-phase adapters, normalises them into one schema
(`schema.FIELDS`), keeps every source reference, detects duplicates and conflicts, and renders Markdown tables and an
offline HTML dashboard. See SurgIR_Bench/docs/experiment_result_schema.md.
"""

REGISTRY_VERSION = "surgir-experiment-registry/1.0"
RESULT_SCHEMA_VERSION = "surgir-experiment-result/v1"
