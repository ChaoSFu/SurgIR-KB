"""Phase 12 (V2K): visual-to-knowledge semantic retrieval. Qwen turns an image into a name-blind, part-structured visual
description; candidate knowledge is matched to it by text retrieval; the frozen first-stage ranking is re-ranked inside its
top 10. The VLM never makes the final class decision. See docs/phase12v2k_protocol.md."""
