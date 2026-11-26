---
prompt_id: image_role
version: v1
task: Classify the role of ONE official manufacturer reference image (frozen VLM, no training).
output: JSON matching knowledge_extraction/llm_tasks.py::ImageRoleJudgement
---
The image is an official reference image published for: {product_name}.

Classify it into exactly one role:
- global_photo: photograph of the whole instrument
- global_illustration: drawing / rendering of the whole instrument
- part_photo: photograph showing only part of the instrument (e.g. a close-up of the jaws or tip)
- part_illustration: drawing / rendering showing only part of the instrument
- technical_drawing: engineering drawing (projections, hidden lines)
- dimension_diagram: drawing or photo whose purpose is to show dimensions
- packaging: packaging, tray or storage container
- unrelated: banner, placeholder, logo, scene that is not the product
- unknown: cannot tell

Also list which instrument parts are visible, as short names (e.g. jaws, tips, blades, ratchet, finger_rings).
Describe only what is visible. If unsure, choose "unknown".
