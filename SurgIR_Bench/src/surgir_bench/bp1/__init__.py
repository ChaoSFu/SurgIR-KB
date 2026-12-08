"""Benchmark phase 1: comparative evaluation on UFG-SIC (hierarchical L1 / L2 recognition).

* taxonomy: the frozen type space (94 SurgIR-KB canonical types), class -> type, type -> L1 and the name index;
* unified: GT-independent mapping of generative answers to type ids, metrics and paired statistics;
* supervised: shared-backbone dual-view classifiers (EfficientNet-B7, ViT-B/16), linear probe and fine-tuning;
* zeroshot: CLIP / SigLIP2 dual-view zero-shot classification over the canonical type names.
"""
