"""Pydantic schemas for all SurgIR-KB entities (schema_version 1.0).

Adjustments relative to the initial schema in the task description (reasons in docs/SCHEMA.md):
  * ImageRecord.product_ids (list) in addition to product_id: one official image file is often
    shared by several SKUs; content-addressed image IDs prevent counting a shared image as
    independent visual evidence for different specifications.
  * Every fact carries evidence_status + source_ref_id + evidence_text + locator, so that any
    statement can be traced to the raw snapshot it was extracted from.
  * Cards carry review_status and rights_status.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "1.0"

EvidenceStatus = Literal["explicitly_documented", "visually_observed", "derived", "unknown", "conflicting"]
ReviewStatus = Literal[
    "auto_extracted_unreviewed", "auto_heuristic_unreviewed", "pending_review", "needs_review_ambiguous",
    "assistant_spot_checked", "expert_verified", "rejected",
]
ImageRole = Literal[
    "global_photo", "global_illustration", "part_photo", "part_illustration", "technical_drawing",
    "dimension_diagram", "packaging", "unrelated", "unknown",
]
SourceType = Literal["html", "json", "jsonld", "nuxt_payload", "pdf", "sitemap", "image"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceRef(_Base):
    source_ref_id: str
    manufacturer: str
    url: str
    final_url: Optional[str] = None
    source_type: SourceType
    raw_path: str
    sha256: str
    fetched_at: str
    http_status: Optional[int] = None
    page: Optional[int] = None


class RawSpec(_Base):
    """A label/value pair exactly as it appears in the official source (no normalisation)."""
    label: str
    value: str
    group: Optional[str] = None
    origin: str                      # e.g. "html:dl/dt-dd", "jsonld:Product.sku", "nuxt:attributes.instrument_curvature"
    source_ref_id: str


class RawImageRef(_Base):
    url: str
    download_url: str
    position: int
    alt: Optional[str] = None
    origin: str                      # where on the page the reference was found
    hint: Optional[str] = None       # source-provided hint (e.g. KLS file suffix '_h_50')
    source_ref_id: str


class VariantLink(_Base):
    relation: str                    # e.g. "length_option", "standard_version", "premium_version", "replacement_part"
    sku: Optional[str] = None
    url: Optional[str] = None
    label: Optional[str] = None
    source_ref_id: str


class DocumentRef(_Base):
    title: str
    url: str
    kind: str                        # brochure_pdf | ifu | catalog_pdf
    source_ref_id: str


class RawProduct(_Base):
    """Phase-1 output: everything the adapter extracted from official sources, unnormalised."""
    schema_version: str = SCHEMA_VERSION
    product_id: str
    manufacturer: str
    sku: str
    product_name: str
    product_url: str
    category_path: list[str] = Field(default_factory=list)
    description: Optional[str] = None
    specs: list[RawSpec] = Field(default_factory=list)
    variants: list[VariantLink] = Field(default_factory=list)
    images: list[RawImageRef] = Field(default_factory=list)
    documents: list[DocumentRef] = Field(default_factory=list)
    source_refs: list[SourceRef]
    acquired_at: str
    adapter: str
    adapter_version: str
    parse_warnings: list[str] = Field(default_factory=list)

    @field_validator("sku")
    @classmethod
    def _sku_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("empty sku")
        return v


class Fact(_Base):
    fact_id: str
    product_id: str
    attribute: str
    value: Any
    unit: Optional[str] = None
    raw_label: Optional[str] = None
    raw_value: Optional[str] = None
    evidence_text: str
    evidence_status: EvidenceStatus
    source_ref_id: Optional[str] = None
    source_image_id: Optional[str] = None
    locator: str
    extraction_method: str           # rule:<name> | llm:<model>@<prompt_version> | vlm:...
    conversion: Optional[dict] = None
    scope: Literal["sku", "variant", "type", "manufacturer"] = "sku"
    review_status: ReviewStatus = "auto_extracted_unreviewed"
    conflicts_with: list[str] = Field(default_factory=list)


class ImageRecord(_Base):
    image_id: str
    product_id: Optional[str]                     # primary product (first seen)
    product_ids: list[str] = Field(default_factory=list)
    source_url: str
    source_urls: list[str] = Field(default_factory=list)
    local_path: Optional[str]
    image_role: ImageRole = "unknown"
    heuristic_role: Optional[str] = None          # role predicted by the heuristic before any review
    role_note: Optional[str] = None
    role_method: Optional[str] = None
    role_confidence: Optional[float] = None
    role_review_status: ReviewStatus = "auto_heuristic_unreviewed"
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    bytes: Optional[int] = None
    sha256: Optional[str] = None
    perceptual_hash: Optional[str] = None
    near_duplicate_of: list[str] = Field(default_factory=list)
    quality_status: str = "unchecked"            # ok | low_resolution | invalid | placeholder | not_downloaded
    quality_flags: list[str] = Field(default_factory=list)
    download_status: str = "pending"             # downloaded | cached | deferred | blocked | failed | skipped_placeholder
    download_error: Optional[str] = None
    source_type: str                             # official_web_image | official_web_rendition | official_pdf_embedded
    source_page: Optional[int] = None
    source_bbox_xyxy: Optional[list[float]] = None
    source_ref_id: Optional[str] = None
    rendition_note: Optional[str] = None
    rights_status: str


class Attribute(_Base):
    """Attribute value with provenance, used inside cards."""
    attribute: str
    value: Any
    unit: Optional[str] = None
    evidence_status: EvidenceStatus
    fact_ids: list[str] = Field(default_factory=list)
    support: Optional[dict] = None   # e.g. {"n_products": 5, "n_with_value": 4, "manufacturers": [...]}
    note: Optional[str] = None


class ObservationRequirement(_Base):
    requirement: str
    rationale: str
    status: Literal["derived_research_hypothesis"] = "derived_research_hypothesis"
    rule_id: str


class PartRef(_Base):
    part_id: str
    part_name: str
    image_ids: list[str] = Field(default_factory=list)


class DerivedGuidance(_Base):
    guidance_id: str
    attribute: str
    observation_requirements: list[ObservationRequirement]
    status: Literal["derived_research_hypothesis"] = "derived_research_hypothesis"


class ProductCard(_Base):
    schema_version: str = SCHEMA_VERSION
    product_id: str
    manufacturer: str
    sku: str
    original_name: str
    normalized_name: str
    canonical_type_id: Optional[str]
    type_mapping: dict                # {"method":..., "confidence":..., "matched_alias":..., "status":...}
    variant_id: Optional[str]
    specialties: list[str] = Field(default_factory=list)
    family: Optional[str] = None
    source_refs: list[str]
    product_url: str
    global_images: list[str] = Field(default_factory=list)
    other_images: list[dict] = Field(default_factory=list)   # {"image_id","image_role"}
    parts: list[PartRef] = Field(default_factory=list)
    source_facts: list[Fact] = Field(default_factory=list)
    visual_observations: list[Fact] = Field(default_factory=list)
    derived_guidance: list[DerivedGuidance] = Field(default_factory=list)
    variant_links: list[dict] = Field(default_factory=list)
    review_status: ReviewStatus = "auto_extracted_unreviewed"
    rights_status: str


class VariantSummary(_Base):
    variant_id: str
    signature: dict
    product_ids: list[str]
    manufacturers: list[str]


class InstrumentTypeCard(_Base):
    schema_version: str = SCHEMA_VERSION
    instrument_type_id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    observed_names: list[str] = Field(default_factory=list)
    specialties: list[str] = Field(default_factory=list)
    family: str
    family_name: str
    variants: list[VariantSummary] = Field(default_factory=list)
    product_ids: list[str] = Field(default_factory=list)
    manufacturers: list[str] = Field(default_factory=list)
    common_attributes: list[Attribute] = Field(default_factory=list)
    variable_attributes: list[dict] = Field(default_factory=list)
    manufacturer_specific_attributes: list[dict] = Field(default_factory=list)
    confusable_types: list[dict] = Field(default_factory=list)
    taxonomy_source: str
    review_status: ReviewStatus = "auto_extracted_unreviewed"


class PartVisualCard(_Base):
    schema_version: str = SCHEMA_VERSION
    part_id: str
    product_id: str
    part_name: str
    parent_image_id: str
    bbox_xyxy: Optional[list[float]] = None       # None = the whole parent image shows the part
    crop_path: Optional[str] = None
    reference_image_ids: list[str] = Field(default_factory=list)
    attributes: list[Attribute] = Field(default_factory=list)
    observation_requirements: list[ObservationRequirement] = Field(default_factory=list)
    visibility: str = "unknown"                    # visible | partially_visible | unknown
    quality_status: str
    localization_method: str                       # official_detail_image | vlm:<model> | manual
    localization_confidence: Optional[float] = None
    source_fact_ids: list[str] = Field(default_factory=list)
    source_ref_ids: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = "pending_review"


class DiscriminativeAttribute(_Base):
    attribute_id: str
    attribute: str
    part: Optional[str]
    comparison: Literal["different", "same", "unknown", "intra_class_variation", "conflicting"]
    candidate_values: list[dict]                   # [{"candidate": id, "values": [...], "fact_ids": [...]}]
    reference_image_ids: list[dict] = Field(default_factory=list)   # [{"candidate": id, "image_ids": [...]}]
    observation_requirements: list[ObservationRequirement] = Field(default_factory=list)
    supporting_fact_ids: list[str] = Field(default_factory=list)
    scope: str
    measurement_caveat: Optional[str] = None
    review_status: ReviewStatus = "auto_extracted_unreviewed"


class DiscriminativeKnowledgeCard(_Base):
    schema_version: str = SCHEMA_VERSION
    discrimination_id: str
    level: Literal["type_vs_type", "variant_vs_variant", "sku_vs_sku"]
    candidate_type_ids: list[str]
    candidate_variant_ids: list[str] = Field(default_factory=list)
    candidate_product_ids: list[str] = Field(default_factory=list)
    generation_reasons: list[str]
    shared_attributes: list[dict] = Field(default_factory=list)
    discriminative_attributes: list[DiscriminativeAttribute] = Field(default_factory=list)
    unknown_attributes: list[dict] = Field(default_factory=list)
    intra_class_variation: list[dict] = Field(default_factory=list)
    unresolved_ambiguities: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = "auto_extracted_unreviewed"


CARD_MODELS = {
    "product_cards": ProductCard,
    "instrument_type_cards": InstrumentTypeCard,
    "part_visual_cards": PartVisualCard,
    "discriminative_cards": DiscriminativeKnowledgeCard,
}
