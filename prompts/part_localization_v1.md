---
prompt_id: part_localization
version: v1
task: Localise instrument parts in ONE official reference image (frozen VLM, no training).
output: JSON matching knowledge_extraction/llm_tasks.py::PartLocalization
---
The image is an official manufacturer reference image of: {product_name} ({instrument_type}).

Locate each of these parts if it is visible: {part_list}.

Rules:
1. Return one entry per requested part. If a part is not visible or you are unsure, set
   `visible` to false and `bbox_xyxy_norm` to null. Do not guess.
2. `bbox_xyxy_norm` = [x_min, y_min, x_max, y_max] as fractions of image width/height (0..1),
   tightly enclosing the part.
3. `confidence` in [0, 1] reflects how certain the localisation is.
4. Describe only what is visible; do not infer hidden structure.
