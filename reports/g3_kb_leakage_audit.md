# G3 KB extension: data-leakage audit

Generated 2026-12-09T09:28:35+00:00 by `scripts/build_g3_extension.py leakage` + `scripts/audit_g3_kb.py`.

Every downloaded G3 image (main pool or not) was compared with the frozen hash records of the sets below. HOSPI and UFG-SIC images were not opened: their SHA-256 / pHash records come from the HOSPI audit cache. pHash is the 64-bit perceptual hash on the EXIF-oriented RGB image (same function as the HOSPI audit); a pair with Hamming distance <= 4 is a candidate for review, not a verdict.

| compared set | images compared | exact SHA-256 | pHash <= 4 candidates |
|---|---|---|---|
| HOSPI | 24924 | 0 | 2 |
| UFG-SIC | 2683 | 0 | 0 |
| KB v1 images | 1720 | 1 | 5 |
| KB v2/v3 derived | 1615 | 1 | 46 |
| FineG KB v1 references | 373 | 0 | 0 |

- G3 images audited: 125; exact duplicates inside the G3 set: 0 (the store is content-addressed, so a file shared by several products is one record).
- Image hosts: www.klsmartin.com (30), ecatalog.bbraun.com (37), cdn.swell.store (58). No URL or file name names a dataset (0 hits for hospi / zenodo / fgvc / ufg / kaggle / roboflow / dataset).
- Historical development: the G3 images were never used by any earlier experiment (new downloads, own storage); the HOSPI G3 pool itself has no recorded exposure (`reports/g3_knowledge_gap_audit.md` section 7).

## Candidates and decisions

Decisions separate the same image file, the same product model and the same physical instrument. A catalogue image of the same model as a test instrument is not leakage by itself; it only means cross-manufacturer or cross-model generalisation is not shown.

| G3 image | set | kind | other (hash record) | Hamming | decision |
|---|---|---|---|---|---|
| img:43c86accfa0f42ae0634 | HOSPI | phash_near | Orthopaedics/Trimed_Wrist_Fixation_System/Trimed_Wrist_Fixation_Fragme | 0 | not_leakage |
| img:6a0b5279a10d9e992969 | HOSPI | phash_near | Orthopaedics/AO_Modular_Hand_System/Hand_Instrument_Tray/Depth_Gauge_f | 4 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v1 images | exact_sha256 | sklar/b3/b31ff695ab5ad41bca7667771d15f77021c160245c0e1183534bce9e8c08c | 0 | not_leakage |
| img:97945226f0bb0150852a | KB v1 images | phash_near | aesculap/9c/9c3eb150e72d366536530e4c1ae87a77b62d32ac4a16ea3df482f5b3df | 4 | not_leakage |
| img:97945226f0bb0150852a | KB v1 images | phash_near | aesculap/c8/c8a4fdc381d3184f66cef06a9cf317a505100276c9ed4f3b5cb04dabc4 | 4 | not_leakage |
| img:9b007c03b8177dcd3935 | KB v1 images | phash_near | aesculap/51/51bdf9a06d341f196baba8f8ccb55539fd2b4dac3ac94a3018fca899ed | 4 | not_leakage |
| img:9b007c03b8177dcd3935 | KB v1 images | phash_near | aesculap/bb/bbbf9bcfe1bb04a92c9b215dc5d0737b8e03c284cda5850d8f2b22f4c7 | 4 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v1 images | phash_near | sklar/b3/b31ff695ab5ad41bca7667771d15f77021c160245c0e1183534bce9e8c08c | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | exact_sha256 | raw/sklar/image/f7/f7679e68c8b490e6aaa5fd3a__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:97945226f0bb0150852a | KB v2/v3 derived | phash_near | raw/aesculap/image/cf/cf6657484534d6f218e992a7__9c3eb150e72d3665.jpg | 4 | not_leakage |
| img:97945226f0bb0150852a | KB v2/v3 derived | phash_near | raw/aesculap/image/de/deb163ed0130eea0bef42347__c8a4fdc381d3184f.jpg | 4 | not_leakage |
| img:9b007c03b8177dcd3935 | KB v2/v3 derived | phash_near | raw/aesculap/image/e4/e4c6ca179fbb4dde8cfbfb2e__bbbf9bcfe1bb04a9.jpg | 4 | not_leakage |
| img:9b007c03b8177dcd3935 | KB v2/v3 derived | phash_near | raw/aesculap/image/f9/f9f1bb252d3363f14729ff76__51bdf9a06d341f19.jpg | 4 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/02/02796bae7f88f6dd814732dd__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/04/04a0cb8cedc4d8e185d2b7ea__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/09/0957961e1c1b5a03f234f288__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/0b/0b1172e861ed0f5a9effd6bb__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/0d/0d789db45339450e70b855e6__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/10/10e0f1d3c19bd8048664b2ce__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/1c/1c648d6d0325fffa1d82dd7e__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/21/21f341b1601d6a5256d87304__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/22/2223c801e0f15d9b5239180a__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/25/25cc1e1a71a5c77063eecc52__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/2e/2eff18c9b3f7c8ca267b4b33__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/33/33c959bcadfda565fb2db80f__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/36/36a22058955d0e0e7640d7c9__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/43/43975c02c07a82db991f2f3b__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/47/474e8ece6a293035d7d689ee__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/48/48a9809d6e8d199dabb74aac__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/4b/4b59089c3950fe774717fc77__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/51/51757df58f753b8f7c7c9abe__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/54/54c8cb857c48affd4c86ec70__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/5a/5afae89919cbcf0ced915001__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/5b/5b1f796d8451a11182965b33__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/63/639ad8ebe8a44a1a80a6810e__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/6a/6af1493ed008155a1690c743__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/70/707f16329c2cead504f89d03__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/71/71b3b01c3a513f0a93e29adb__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/71/71f11f3c2ca8097700b587df__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/72/7245bbc4bc6ffbb54320e48d__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/72/72b6d8a1aa291b5973a170fc__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/73/734392df6a2d1ae62b8b0c87__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/77/77ddd94c9c784be0ebb4ed55__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/86/8691828253212b1de7c47fb0__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/8d/8dd5fa8a88938389e2b32bc3__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/94/94ff1d272888b6bbd28e42e3__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/95/9547b3646099e4eb0926f735__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/b1/b1853975e38537ce410b5cc2__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/b7/b70560eb35c304f566ad51af__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/c9/c9f91d93b9960178f8e9d67e__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/d2/d23c43a4dcde74b05a58bb92__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/d7/d7bb34180ab13207704d1364__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/e4/e4a10fa40410d22b2071dfe0__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/e6/e6d152914594ffb16a90978d__b31ff695ab5ad41b.webp | 0 | not_leakage |
| img:b31ff695ab5ad41bca76 | KB v2/v3 derived | phash_near | raw/sklar/image/f7/f7679e68c8b490e6aaa5fd3a__b31ff695ab5ad41b.webp | 0 | not_leakage |

## Independence of the knowledge

- Independent image source: every reference image comes from an official manufacturer page (Aesculap, KLS Martin, Sklar).
- Independent product source / manufacturer: the HOSPI G3 instruments come mostly from DePuy Synthes (AO), TriMed, Medtronic and Stryker systems, whose documents are not used (permission pending or not allowed). The extension therefore describes the types through other manufacturers' products: recognition with it would test cross-manufacturer transfer, and the same product model as the test instrument is not in the KB.
- Independent physical instrument: no G3 reference image shows a HOSPI instrument (no hash match).

