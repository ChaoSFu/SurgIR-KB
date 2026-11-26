# Image-role heuristic: visual spot check

Sample: 30 web images per manufacturer (first 30 by content-hash order = pseudo-random), labelled by visual
inspection (`assistant_spot_checked`; not an expert annotation). Reviewed labels override the heuristic in
`data/manifests/images.jsonl`; all other images keep `auto_heuristic_unreviewed`. Sheets: `reports/review_samples/`.

| source | n | exact role acc. | global-vs-part acc. | photo-vs-illustration acc. (on images that are either) |
|---|---|---|---|---|
| aesculap | 30 | 0.60 | 0.80 | 0.79 |
| klsmartin | 30 | 0.90 | 0.93 | 0.97 |
| sklar | 30 | 0.90 | 0.93 | 0.96 |
| **all** | 90 | **0.80** | | |

**Full Aesculap pass:** every downloaded Aesculap image with a review (538 images) - heuristic exact-role accuracy 0.55. Reviewed roles: global_photo 259, part_photo 121, part_illustration 116, technical_drawing 21, global_illustration 12, dimension_diagram 7, unrelated 1, unknown 1.

## Confusion on the random sample (reviewed -> heuristic)

| reviewed | heuristic | n |
|---|---|---|
| global_illustration | global_illustration | 34 |
| global_photo | global_photo | 23 |
| part_illustration | part_illustration | 11 |
| global_photo | part_photo | 5 |
| part_illustration | part_photo | 4 |
| part_illustration | global_illustration | 3 |
| unrelated | unrelated | 3 |
| part_photo | part_illustration | 2 |
| global_photo | unrelated | 1 |
| part_photo | part_photo | 1 |
| global_illustration | global_photo | 1 |
| unknown | global_illustration | 1 |
| global_photo | global_illustration | 1 |

## Findings

* KLS Martin: the file-suffix convention (`_h_` overall rendering, `_n_` working-end drawing) is reliable; errors come from
  images without suffix (system-assembly scenes, side profiles, 3D renderings).
* Aesculap: tightly cropped whole-instrument photos vs. working-end drawings and close-ups are hard to separate with pixel
  statistics (thin outline drawings, high-contrast serration renders). Therefore ALL Aesculap images were reviewed visually
  (sheets `reports/review_samples/aes_review_*.png`, frozen id lists next to them); reviewed roles override the heuristic.
* Sklar: catalogue drawings vs. photos are mostly separable; studio-grey backgrounds and discontinued banners handled in v3.
* Recommended next step: `surgir-kb llm --task parts` / a VLM role pass (dry-run implemented), then review.
