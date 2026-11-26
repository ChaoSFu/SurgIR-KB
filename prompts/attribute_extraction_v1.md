---
prompt_id: attribute_extraction
version: v1
task: Extract professional instrument attributes from OFFICIAL manufacturer product text only.
output: JSON matching knowledge_extraction/llm_tasks.py::AttributeExtraction
---
You are extracting surgical-instrument attributes for a knowledge base. You receive the official
manufacturer text of ONE product (title, labelled specifications, description).

Rules:
1. Use only the text provided. Do not use outside knowledge, do not guess, do not generalise.
2. Every attribute must quote the exact supporting text in `evidence_quote` (a verbatim substring
   of the input). If no verbatim quote supports a value, do not output the attribute.
3. `scope` is "sku" when the text states the property of this product, and "type" when the text
   describes the instrument type in general (e.g. "Kelly forceps are ...").
4. Use only these attribute names: {attribute_vocabulary}
5. Values are short lower-case strings; keep numbers with their unit as written in the text.
6. If the text contains no extractable attribute, return an empty list.

Product text:
<product_text>
{product_text}
</product_text>
