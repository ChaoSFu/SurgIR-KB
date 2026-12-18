"""Phase 11A.2 / 11B: Knowledge-guided Adaptive Visual Evidence Acquisition and Verification (KAVE).

Modules (docs/phase11b_protocol.md):
  knowledge  - KB v1.2 (KB v1.1 + reviewed overlay), pilot attribute views, knowledge blocks for prompts
  rules      - observation consistency rules (same logic as the 11A.1 review page)
  inputs     - TopCam / native-resolution crop / SideView inputs, leakage-safe images, pixel hashes
  prompts    - frozen prompt templates (choice, name-blind observation)
  parse      - JSON parsing of choice and observation responses
  policy     - evidence fusion, adaptive acquisition (module 4), knowledge-grounded verification and re-ranking (module 5)
  engine     - method execution (B01-B08, R08, AO1-AO4) with the shared call cache
Nothing here reads an answer key.
"""
