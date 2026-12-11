"""Phase catalogue: one entry per research phase, in chronological order. Commits and branches are those of the
phase's protocol and results commits (git log); `results_commit` is the commit that froze the phase's results. A phase
without a results commit is RUNNING and its numbers are not imported as final results.

`hypothesis`, `modules`, `outcome`, `decision`, `kept`, `dropped` summarise the formal report of the phase (used by
method_evolution.md); they are short paraphrases, the report file is the evidence.
"""
from __future__ import annotations

PHASES: dict[str, dict] = {}


def _p(code, order, label, branch, results_commit, date, protocol=None, report=None, config=None, **kw):
    PHASES[code] = dict(code=code, order=order, label=label, branch=branch, results_commit=results_commit, date=date,
                        protocol=protocol, report=report, config=config, **kw)


_p("KB1", 0, "SurgIR-KB v1.0 (official-catalogue multimodal knowledge base)", "main", "160207c", "2026-11-26",
   report="docs/ (KB v1 pipeline)", kind="knowledge_base",
   hypothesis="An official-catalogue KB (types, reference images, part close-ups, texts) can support training-free recognition.",
   modules="KB v1: 94 instrument types, reference images, type texts", outcome="KB built (hash 7ffc2306…, 133 files)",
   decision="foundation", kept="KB v1 (frozen for all later experiments)", dropped="")
_p("E1", 1, "E1 VLM zero-shot dual-view recognition", "bench/e1-zero-shot / kb/text-knowledge-base", "8ad0db4", "2026-11-27",
   protocol="SurgIR_Bench/README.md §6", report="SurgIR_Bench/reports/compare_full.md",
   hypothesis="A general VLM can name fine-grained instruments zero-shot from the two views.",
   modules="Qwen3.5-9B / qwen4-max, zero_shot_v1 prompt", outcome="L2 2.7% (Qwen3.5-9B, 1,130 samples); qwen4-max provider default 30.6% on test_v2",
   decision="baseline", kept="E1 as the zero-shot baseline", dropped="")
_p("E3", 2, "E3 VLM + FineG-RAG (re-implementation)", "bench/e1-zero-shot", "05560c2", "2026-11-27",
   protocol="SurgIR_Bench/README.md §10", report="SurgIR_Bench/reports/compare_full.md",
   hypothesis="Image-to-image retrieval of KB references (FineG-RAG) gives the VLM the right candidates.",
   modules="DINOv2 FineG KB, retrieved reference images in the prompt", outcome="L2 6.9% on 1,130 samples (E3 47f53c7e); 8.9% dev_v2 (01500004)",
   decision="baseline", kept="E3 01500004 as the FineG-RAG baseline (B10)", dropped="other E3 variants")
_p("E2", 3, "E2 VLM + Text RAG over the Text KB", "kb/text-knowledge-base", "d103472", "2026-11-28",
   protocol="SurgIR_Bench/README.md §10b", report="SurgIR_Bench/reports/compare_dev_v2_local.md",
   hypothesis="Retrieving text descriptions (Text KB 1.0) from a VLM description helps recognition.",
   modules="describe call, text-KB retrieval, answer call", outcome="L2 3.2% dev_v2 (no gain over E1)",
   decision="baseline", kept="E2 as the Text-RAG baseline (B09)", dropped="")
_p("E4", 4, "E4 AD-VRAG (adaptive discriminative visual retrieval)", "kb/text-knowledge-base", "4fe804b", "2026-11-29",
   protocol="SurgIR_Bench/README.md §10c", report="SurgIR_Bench/reports/compare_e4_dev_v2.md",
   hypothesis="Adaptive part / card evidence on top of FineG retrieval helps the VLM disambiguate.",
   modules="evidence package, recall, trigger, observe, part retrieval", outcome="best E4 variants L2 18.5% dev_v2 (global / generic)",
   decision="NO-GO (superseded by retrieval diagnostics)", kept="", dropped="AD-VRAG cards / parts / always variants")
_p("RS1", 5, "Retrieval diagnostics stage 1 (R0-R4)", "kb/text-knowledge-base", "884db8d", "2026-11-29",
   protocol="SurgIR_Bench/README.md §10d", report="SurgIR_Bench/README.md §10d",
   hypothesis="Candidate recall of the DINOv2 retriever is the bottleneck; fusion / foreground / parts may fix it.",
   modules="foreground crop, view-decoupled fusion, part close-ups", outcome="R2 view-decoupled best by R@20 (81.5%); foreground crop and parts hurt",
   decision="keep R2 mechanism", kept="view-decoupled type fusion", dropped="fg_v1 crop (R1), part channel (R3)")
_p("RS2", 6, "Retrieval diagnostics stage 2 (R5-R10)", "kb/text-knowledge-base", "74855a5", "2026-11-30",
   protocol="SurgIR_Bench/configs/retrieval_stage2.yaml", report="SurgIR_Bench/docs/retrieval_stage2_dev_v2.md",
   hypothesis="Rotation-aware references, safe ROI, larger gallery or hubness calibration raise recall.",
   modules="rotation, safe ROI, 901-image gallery, hubness calibration, E1 semantic rescue", outcome="rotation +R@5 (p=0.007); gallery / hubness / rescue hurt",
   decision="keep rotation", kept="reference rotation", dropped="full gallery (R7), hubness calibration (R8), E1 rescue (R9)")
_p("RS3", 7, "Retrieval diagnostics stage 3 (R11-R14: DINOv3, SigLIP2 I2I / I2T, RRF)", "kb/text-knowledge-base", "ef70d4c", "2026-11-30",
   protocol="SurgIR_Bench/configs/retrieval_stage3.yaml", report="SurgIR_Bench/docs/retrieval_stage3_dev_v2.md",
   hypothesis="Other frozen encoders and image-to-text retrieval over KB texts fix the domain gap.",
   modules="DINOv3, SigLIP2 I2I + rotation (R12b), SigLIP2 I2T on KB v1 texts (R13), RRF (R14)", outcome="R14 R@1 34.7% R@20 96.0% dev_v2",
   decision="GO: R14 becomes the frozen retriever (SurgIR-R)", kept="R12b, R13, R14", dropped="DINOv3 (R11)")
_p("ADR", 8, "Phase 4 ADR (adaptive discriminative retrieval over the R14 top 20)", "kb/text-knowledge-base", "874e7e9", "2026-11-30",
   protocol="SurgIR_Bench/docs/adr_phase4_dev_v2.md", report="SurgIR_Bench/docs/adr_phase4_dev_v2.md",
   hypothesis="VLM fine-detail observations of discriminative attributes re-rank the R14 top 20.",
   modules="ADR plans, observation calls, re-ranking (A1-A3)", outcome="R@1 drops (A2 34.7% -> 25.0%, p=0.02) through wrong fine-detail observations",
   decision="NO-GO", kept="", dropped="VLM attribute observation re-ranking")
_p("KB2", 9, "KB v2 (educational / discriminative layer)", "kb/text-knowledge-base", "3c47b96", "2026-11-30", kind="knowledge_base",
   hypothesis="Educational sources add discriminative knowledge.", modules="KB v2 from six fixed sources + LLM extraction",
   outcome="built", decision="knowledge version", kept="KB v2 (evaluated in Phase 8A K02)", dropped="")
_p("KB3", 10, "KB v3 (unified multimodal knowledge expansion, rules / qwen4-max)", "kb/text-knowledge-base", "516d4f5", "2026-12-02", kind="knowledge_base",
   hypothesis="Rules and LLM extraction from catalogues expand morphology knowledge.", modules="KB v3 pre_llm, rules_baseline, qwen4max",
   outcome="built", decision="knowledge version", kept="KB v3 releases (evaluated in Phase 8A K03-K05)", dropped="")
_p("MG1", 11, "Multimodal retrieval phase 1: multi-granular / view-aware text (T0-T4)", "bench/multigranular-retrieval", "c473fa8", "2026-12-02",
   protocol="SurgIR_Bench/configs/retrieval_mg.yaml", report="SurgIR_Bench/docs/retrieval_mg_phase1_dev_v2.md",
   hypothesis="Multi-granular and view-aware type texts beat the R13 texts.",
   modules="T1 names, T2-T4 multi-granular texts, top / side text", outcome="T3 MRR 0.184 vs T0 0.445; R13 gain comes from names",
   decision="NO-GO", kept="R13 texts", dropped="multi-granular / view-aware texts")
_p("MG2", 12, "Multimodal retrieval phase 2: knowledge effectiveness + E4-New candidate recognition", "bench/multigranular-retrieval", "2a49ced", "2026-12-02",
   protocol="SurgIR_Bench/docs/retrieval_p2_dev_v2.md", report="SurgIR_Bench/docs/retrieval_p2_dev_v2.md",
   hypothesis="KB v1 text helps the VLM choose among R14 candidates.",
   modules="E4-New A (names), B (+KB v1 text), C (+image); text knowledge controls K0-K3", outcome="A 40.3%, B 23.4% (-16.9, p=0.0003), C 37.1% dev_v2",
   decision="keep A (names only)", kept="candidate names prompt (A)", dropped="KB v1 text in the prompt (B)")
_p("MG3", 13, "Phase 3: visual evidence effectiveness (D0 / D1 / A20)", "bench/multigranular-retrieval", "627e4e9", "2026-12-02",
   protocol="SurgIR_Bench/docs/retrieval_p3_dev_v2.md", report="SurgIR_Bench/docs/retrieval_p3_dev_v2.md",
   hypothesis="Reference images (D0 / D1) or a larger candidate list (A20) help the VLM.",
   modules="reference images in the prompt, top-20 names", outcome="D1 41.1 vs A 40.3 n.s.; A20 21.8 (-18.5)",
   decision="NO-GO for images and top 20", kept="A (top-5 names)", dropped="A20, D1")
_p("TV2", 14, "test_v2 confirmation (pre-registered, one-shot)", "bench/multigranular-retrieval", "51e208f", "2026-12-04",
   protocol="SurgIR_Bench/docs/test_v2_confirmation_plan.md", report="SurgIR_Bench/docs/test_v2_confirmation_report.md",
   hypothesis="The dev_v2 findings (A > E1/E2/E3, B < A, A20 < A, D1 > D0) hold on test_v2.",
   modules="TV2 arms A, B, C, D0, D1, A20, C-B1 + retrieval arms", outcome="A 29.3% beats E1 / E2 / E3; A20 < A confirmed; B < A, D1 > D0 not confirmed",
   decision="A stays the default (SurgIR-V)", kept="SurgIR-V (A)", dropped="D1")
_p("NG1", 15, "Next Generation phase 1: small-set candidate comparison", "bench/multigranular-retrieval", "24952be", "2026-12-07",
   protocol="SurgIR_Bench/docs/ng1_small_set_dev_v2.md", report="SurgIR_Bench/docs/ng1_small_set_dev_v2.md",
   hypothesis="Pairwise / group comparison of candidates beats open naming.", modules="P2-P5 comparison prompts",
   outcome="no method beats P0 (40.3%)", decision="NO-GO", kept="", dropped="setwise / pairwise comparison")
_p("NG2", 16, "Next Generation phase 2: structure-aware part matching (KB-only)", "bench/multigranular-retrieval", "0e07ec9", "2026-12-07",
   protocol="SurgIR_Bench/docs/ng2_structure_matching_dev_v2.md", report="SurgIR_Bench/docs/ng2_structure_matching_dev_v2.md",
   hypothesis="Working-end / handle part matching is more discriminative than the global view.", modules="part ROIs, L0-L4 matching",
   outcome="L1 working end R@1 35.1 vs L0 global 47.3 (-12.1)", decision="NO-GO (gate failed, 2B not run)", kept="", dropped="part matching")
_p("NG3", 17, "Next Generation phase 3: family priors (3A) and domain-reducing matching (3B)", "bench/multigranular-retrieval", "eab68fb", "2026-12-07",
   protocol="SurgIR_Bench/docs/ng3_hierarchy_domain_dev_v2.md", report="SurgIR_Bench/docs/ng3_hierarchy_domain_dev_v2.md",
   hypothesis="Family priors and grayscale / edge representations reduce domain shift.", modules="H1 / H2 family priors, G1 grayscale, G2 edges",
   outcome="H2 R@5 75.8 vs 69.4 (narrow); G1 +0.8 n.s., G2 -8.0", decision="H2 needs confirmation; representation route stopped", kept="H2 (to phase 4)", dropped="grayscale / edge / silhouette")
_p("NG4", 18, "Next Generation phase 4: hierarchical retrieval validation", "bench/multigranular-retrieval", "3541d03", "2026-12-07",
   protocol="SurgIR_Bench/docs/ng4_hierarchy_validation_dev_v2.md", report="SurgIR_Bench/docs/ng4_hierarchy_validation_dev_v2.md",
   hypothesis="Family priors (H2-H4) that raise R@5 also raise recognition.", modules="H3 family prototypes, H4 RRF",
   outcome="R@5 79.8 (H4) but L2 38.7 vs P0 40.3", decision="NO-GO", kept="", dropped="family priors")
_p("NG5", 19, "Next Generation phase 5: cross-VLM validation (Qwen3.5-9B vs qwen4-max)", "bench/multigranular-retrieval", "cfaaf54", "2026-12-08",
   protocol="SurgIR_Bench/docs/ng5_cross_vlm_dev_v2.md", report="SurgIR_Bench/docs/ng5_cross_vlm_dev_v2.md",
   hypothesis="Candidate assistance and its failure modes hold for a stronger VLM.", modules="M0-M3 x {A, B, R}",
   outcome="assistance +36-38 for both; top-20 degradation model-dependent; R:M3 54.0% (provider default)", decision="descriptive", kept="", dropped="M4 not run")
_p("NG6", 20, "Next Generation phase 6: fair retrieval baseline, controlled thinking, visual references", "bench/multigranular-retrieval", "83b2c19", "2026-12-08",
   protocol="SurgIR_Bench/docs/ng6_reasoning_visual_knowledge_dev_v2.md", report="SurgIR_Bench/docs/ng6_reasoning_visual_knowledge_dev_v2.md",
   hypothesis="Thinking or fixed references improve qwen4-max over R14 / H4 candidates.", modules="6A generators F0-F4, 6B T0-T3 x 3 replicates, 6C T4 / T5",
   outcome="thinking T3-T1 +0.5; references T5-T1 +0.3", decision="NO-GO (insufficient evidence)", kept="", dropped="thinking, fixed references")
_p("BP1", 21, "Benchmark phase 1: UFG-SIC comparative evaluation B01-B17, B16S / B17S (test_v2)", "bench/multigranular-retrieval", "90f1249", "2026-12-08",
   protocol="SurgIR_Bench/docs/benchmark_phase1_ufgsic_protocol.md", report="SurgIR_Bench/docs/benchmark_phase1_results_ufgsic.md",
   config="SurgIR_Bench/configs/benchmark_phase1/protocol.yaml",
   hypothesis="Supplementary benchmark of all baselines under one evaluator (test_v2 already unblinded).", modules="B01-B15, amendment 2 B16 / B17, amendment 3 B16S / B17S",
   outcome="SurgIR 30.8% best without task labels (= R14 direct, VLM adds +0.0); supervised 85-91%", decision="benchmark", kept="", dropped="")
_p("BP1C", 22, "Controlled comparison C0-C4 (retriever, compact knowledge, recognition mechanism)", "bench/multigranular-retrieval", "30f3b4f", "2026-12-09",
   protocol="SurgIR_Bench/docs/benchmark_rar_surgir_controlled_protocol.md", report="SurgIR_Bench/docs/benchmark_rar_surgir_controlled_results.md",
   config="SurgIR_Bench/configs/benchmark_phase1/controlled_rar_surgir.yaml",
   hypothesis="Isolate retriever vs knowledge vs recognition mechanism (RAR vs SurgIR).", modules="C0-C4",
   outcome="only the retriever helps (C2-C1 +15.9); no VLM step beats R14 direct", decision="descriptive", kept="R14 retriever", dropped="")
_p("HOSPI1", 23, "HOSPI phases 0-1 + UFG-SIC single-view ablation (test_v2)", "bench/multigranular-retrieval", "c3200d4", "2026-12-09",
   protocol="SurgIR_Bench/docs/hospi_external_validation_protocol.md", report="SurgIR_Bench/docs/hospi_external_validation_results.md",
   hypothesis="Single-view (TopCam) retrieval on UFG-SIC is comparable to dual view before external validation.", modules="V01-V09, D01-D03 view ablation",
   outcome="TopCam-only R14 36.4% vs dual 30.8% on test_v2 (exploratory)", decision="single image is viable", kept="", dropped="")
_p("HOSPI2", 24, "HOSPI phase 2: frozen-KB single-view retrieval H01-H04 on G1 + G2", "bench/multigranular-retrieval", "16a6c4d", "2026-12-09",
   protocol="SurgIR_Bench/docs/hospi_external_validation_protocol.md", report="SurgIR_Bench/docs/hospi_external_validation_results.md",
   hypothesis="The frozen KB retrievers transfer to HOSPI-Tools images.", modules="H01 DINOv2, H02 SigLIP2 I2I, H03 SigLIP2 I2T, H04 SurgIR-R",
   outcome="SurgIR-R L2 30.8% on 2,185 single-instrument images (G1 55.1%, G2 9.9%); I2T alone 34.1%", decision="external validation", kept="", dropped="")
_p("HOSPI3", 25, "HOSPI phase 3: full G1 benchmark B01-B17 (single image) + matched UFG-SIC TopCam", "bench/multigranular-retrieval", "4f7feda", "2026-12-09",
   protocol="SurgIR_Bench/docs/hospi_phase3_cross_domain_protocol.md", report="SurgIR_Bench/docs/hospi_phase3_results.md",
   config="SurgIR_Bench/configs/hospi_external/benchmark_phase3/phase3.yaml",
   hypothesis="Cross-domain robustness of all 17 methods on HOSPI G1.", modules="B01-B17 single image; TopCam-trained supervised models",
   outcome="SigLIP2 zero-shot 57.4%, SurgIR-R 55.1%, SurgIR-V 34.3% on G1; supervised 9-39%", decision="benchmark", kept="", dropped="")
_p("KBG3", 26, "KB G3 extension kb_v1_extended_g3", "bench/multigranular-retrieval", "ab091b0", "2026-12-09", kind="knowledge_base",
   hypothesis="Extend KB v1 to HOSPI G3 orthopaedic types.", modules="append-only overlay", outcome="built", decision="knowledge version", kept="kb_v1_extended_g3", dropped="")
_p("P7A", 27, "Phase 7A CAKI (coverage-aware knowledge intervention)", "research/phase7a-caki", "cbeae55", "2026-12-09",
   protocol="SurgIR_Bench/docs/phase7a_caki_protocol.md", report="SurgIR_Bench/docs/phase7a_caki_results.md",
   config="SurgIR_Bench/configs/phase7a_caki.yaml",
   hypothesis="Reliability-aware routing between I2I and I2T by knowledge coverage beats fixed RRF.", modules="stability estimate, one-sided routing",
   outcome="stability AUROC 0.683 not better than random removal; routing 41.9% vs 81.4% R14 order", decision="NO-GO (gate); fusion / ablations not run", kept="", dropped="CAKI routing")
_p("P8", 28, "Phase 8 knowledge utilization (8.0 / 8A / 8B / 8C)", "research/phase8-knowledge-utilization", "744a612", "2026-12-10",
   protocol="SurgIR_Bench/docs/phase8_knowledge_utilization_protocol.md", report="reports/phase8_final_summary.md",
   hypothesis="Better knowledge versions / types / representations improve I2T and fused retrieval.", modules="K00-K06, T01-T07, A01-A07, NP, F-* fusion",
   outcome="F-T02 (names + aliases + R12b RRF) best on dev_v2; morphology knowledge adds little", decision="keep F-T02, F-A07 as candidates", kept="F-T02 (Name + Alias Global RRF)", dropped="KB v2 / v3 / Text KB arms as default")
_p("P9A", 29, "Phase 9A G3 qwen4-max knowledge extraction (114 calls, US$1.83)", "research/phase8-knowledge-utilization", "323b472", "2026-12-10", kind="knowledge_base",
   hypothesis="LLM extraction of G3 morphology knowledge.", modules="qwen4-max extraction, AI-assisted pre-review", outcome="g3 LLM knowledge (not human-verified)",
   decision="knowledge version", kept="g3_llm_clean_v1 (Phase 9B)", dropped="")
_p("G3", 30, "HOSPI G3 benchmark (Phase 9B) - Mac retrieval methods; server methods pending", "research/hospi-g3-benchmark", "5a74555", "2026-12-10",
   protocol="SurgIR_Bench/docs/hospi_g3_benchmark_protocol.md", report="reports/hospi_g3_benchmark_results.md",
   hypothesis="Extended G3 knowledge transfers to 5,531 HOSPI G3 frames.", modules="B12-B15, B18-B22 (G3 extension, rules vs LLM knowledge)",
   outcome="interim: Mac methods done; server methods B01-B11, B16, B17 not synced", decision="interim", kept="", dropped="")
_p("P10A", 31, "Phase 10A SigLIP2 local patch matching feasibility", "research/phase10a-siglip2-local-feasibility", "f7b6957", "2026-12-10",
   protocol="SurgIR_Bench/docs/phase10a_siglip2_local_feasibility_protocol.md", report="reports/phase10a_final_summary.md",
   config="SurgIR_Bench/configs/phase10a_local_matching.yaml",
   hypothesis="SigLIP2 patch-level matching adds evidence the global embedding misses.", modules="L04 uniform patch, L05 foreground patch, 768 px, RRF in top 10",
   outcome="L04 33.1 vs global 21.8 (n.s.); L08-F 41.1 vs R14 34.7", decision="CONDITIONAL GO", kept="uniform patch matching, top-10 RRF", dropped="foreground filtering, 768 input")
_p("P10AP", 32, "Phase 10A+ local representation and discriminative matching refinement", "research/phase10aplus-local-matching-refinement", "d9c3f61", "2026-12-10",
   protocol="SurgIR_Bench/docs/phase10aplus_protocol.md", report="reports/phase10aplus_final_summary.md",
   config="SurgIR_Bench/configs/phase10aplus.yaml",
   hypothesis="Preprocessing, foreground, correspondence and candidate-contrast refinements improve local matching.", modules="P01-P03, M02-M04, S01-S02, D00-D01, V00-V04, C00-C07, A01-A05",
   outcome="only P02 safe crop entered; A05-FT02 51.6% dev_v2", decision="GO for the simple method only", kept="P02 safe foreground crop, A05-FT02 (SurgIR-MG-v1)", dropped="padding, soft foreground, mutual NN, geometry, CCLM")
_p("P10B0", 33, "Phase 10B.0 frozen SurgIR-MG-v1 on UFG-SIC test_v2 (retrospective)", "research/phase10b0-frozen-test-evaluation", "b94a4f4", "2026-12-10",
   protocol="SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md", report="reports/phase10b0_final_summary.md",
   config="SurgIR_Bench/configs/phase10b0_frozen_test.yaml",
   hypothesis="The dev-selected SurgIR-MG-v1 holds on test_v2.", modules="T01-T09 (frozen)",
   outcome="L2 38.8% vs R14 30.8% and F-T02 30.6% (Holm-significant); no TopCam-only gain", decision="confirmed (retrospective)", kept="SurgIR-MG-v1", dropped="")
_p("P10B1", 34, "Phase 10B.1 domain-independent localization and single-view retrieval", "research/phase10b1-domain-independent-localization", "71f80e4", "2026-12-11",
   protocol="SurgIR_Bench/docs/phase10b1_protocol.md", report="reports/phase10b1_final_summary.md",
   config="SurgIR_Bench/configs/phase10b1_localization.yaml",
   hypothesis="A generic (UFG-independent) localizer makes TopCam-only local evidence useful.", modules="R01-R05 localizers, Q-/G1-/G2- arms, A00-A04 reference ROI",
   outcome="R03 local 29.8 (= P02) but F-T02 + R03 local 41.9 = F-T02 (TopCam)", decision="CONDITIONAL GO", kept="R03 generic foreground", dropped="R04 saliency, R05 SAM, reference-side ROI")
_p("P10B2", 35, "Phase 10B.2 single-view reference discriminability and evidence-aware fusion", "research/phase10b2-single-view-discriminative-fusion", "4bb6db7", "2026-12-11",
   protocol="SurgIR_Bench/docs/phase10b2_protocol.md", report="reports/phase10b2_final_summary.md",
   config="SurgIR_Bench/configs/phase10b2.yaml",
   hypothesis="Reference discriminability correction and evidence-aware fusion give a TopCam-only gain over F-T02.", modules="H00-H03 reference priors, F00-F06 fusion, E00-E05 consensus rules",
   outcome="no single-view fusion beats F-T02 (41.9); KB-only prior helps vs the top-1 distractor, gains not robust", decision="CONDITIONAL GO", kept="H01 KB-only cross-class prior (diagnostic)", dropped="three-branch fusion, consensus rules")


def phase(code: str) -> dict:
    return PHASES[code]
