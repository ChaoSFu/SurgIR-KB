"""Pydantic schemas of the SurgIR-KB Text Knowledge Base (text_kb schema 1.0).

Layers: SourceField (verbatim official text, with location) -> TextFact (one verified statement with a stable
fact_id) -> ProductCard -> InstrumentVariantCard / InstrumentTypeCard / FamilyCard -> CorpusDoc (retrieval).
Every aggregated statement cites product_ids and fact_ids. LLM output is validated against LLMProductExtraction
before any of it can become a TextFact; facts whose supporting_text is not found in the cited source field are
rejected and never enter the release.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

TEXT_KB_SCHEMA_VERSION = "1.0"

Polarity = Literal["present", "absent"]
Scope = Literal["product", "type_statement"]
FactCategory = Literal["identity", "category", "visual_appearance", "structure", "part_attribute", "dimension",
                       "material", "clinical_function", "variant"]
ReviewStatus = Literal["pending", "auto_verified_source", "expert_verified", "rejected"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------------------------------------ sources
class SourceField(_Strict):
    field_id: str
    product_id: str
    manufacturer: str
    source_ref_id: str
    source_type: Literal["html", "pdf"]
    url: Optional[str] = None
    pdf_filename: Optional[str] = None
    page: Optional[int] = None
    locator: str                       # e.g. jsonld:Product.name | html:dl/dt-dd[3] | pdf:<file>#page=27;line=5
    label: str                         # original field name
    text: str                          # verbatim (whitespace-normalised) official text
    content_sha256: str
    raw_sha256: Optional[str] = None   # sha256 of the raw snapshot the field was parsed from
    knowledge_relevant: bool = True    # False = administrative field (not sent to the LLM)


class SourceDocument(_Strict):
    product_id: str
    manufacturer: str
    sku: str
    original_name: str
    product_url: Optional[str]
    category_path: list[str] = []
    fields: list[SourceField]
    source_hash: str                   # hash over all knowledge-relevant field texts (cache key component)
    canonical_type_id: Optional[str] = None
    family_id: Optional[str] = None
    type_mapping_status: Optional[str] = None
    image_ids: list[str] = []


# ------------------------------------------------------------------------------------------------ facts
class Verification(_Strict):
    supporting_text_found: bool
    value_in_support: Optional[bool] = None    # numbers / enum synonyms present in the supporting text
    method: str = "normalised_substring"


class TextFact(_Strict):
    fact_id: str
    product_id: str
    manufacturer: str
    attribute: str
    part: str
    category: FactCategory
    value: str | float | int
    polarity: Polarity = "present"
    original_value: Optional[str | float | int] = None
    original_unit: Optional[str] = None
    normalized_value: Optional[float] = None
    normalized_unit: Optional[str] = None
    measurement_type: Optional[Literal["nominal", "measured"]] = None
    nominal_pair: Optional[dict] = None        # manufacturer mm <-> inch statement of the same field (not strict equivalence)
    scope: Scope = "product"
    evidence_type: Literal["official_text"] = "official_text"
    source_ref_id: str
    source_field_id: str
    source_url: Optional[str] = None
    pdf_filename: Optional[str] = None
    page: Optional[int] = None
    field_label: str
    locator: str
    supporting_text: str
    source_content_hash: str
    extraction_method: str                     # rule:<...> | llm:<provider>/<model>
    extraction_id: Optional[str] = None
    legacy_fact_id: Optional[str] = None
    verification: Verification
    visual: bool = True
    review_status: ReviewStatus = "pending"
    schema_version: str = TEXT_KB_SCHEMA_VERSION


# ------------------------------------------------------------------------------------------------ LLM I/O
class LLMQuote(_Strict):
    value: str
    supporting_text: str
    field_id: str


class LLMFact(_Strict):
    attribute: str
    other_attribute_name: Optional[str] = None
    part: Optional[str] = None
    category: FactCategory
    value: str
    polarity: Polarity = "present"
    original_value: Optional[str] = None
    original_unit: Optional[str] = None
    normalized_value_mm: Optional[float] = None
    scope: Scope = "product"
    supporting_text: str = Field(min_length=1)
    field_id: str


class LLMProductExtraction(_Strict):
    instrument_family: Optional[LLMQuote] = None
    instrument_type: Optional[LLMQuote] = None
    aliases: list[LLMQuote] = []
    facts: list[LLMFact] = []
    clinical_function: Optional[LLMQuote] = None
    unknown_attributes: list[str] = []


class ExtractionRecord(_Strict):
    extraction_id: str
    product_id: str
    cache_key: str
    provider: str
    model_name: str
    model_version: Optional[str] = None
    prompt_version: str
    prompt_sha256: str
    schema_sha256: str
    source_hash: str
    params: dict
    status: Literal["success", "invalid_json", "schema_error", "api_error", "skipped"]
    error: Optional[str] = None
    raw_response: Optional[str] = None
    parsed: Optional[dict] = None
    n_facts_accepted: int = 0
    n_facts_rejected: int = 0
    usage: dict = {}
    cost_usd: Optional[float] = None
    latency_ms: Optional[float] = None
    from_cache: bool = False
    extracted_at: str


# ------------------------------------------------------------------------------------------------ cards
class AttributeSummary(_Strict):
    attribute: str
    part: str
    values: dict[str, int]                     # value -> number of products stating it
    status: Literal["type_common", "manufacturer_specific", "variable", "conflicting", "single_product"]
    n_products_known: int
    n_products_supporting: int                 # for type_common / manufacturer_specific: products with the value
    n_products_conflicting: int
    n_products_total: int
    manufacturers: list[str]
    supporting_fact_ids: list[str]
    supporting_product_ids: list[str]


class ProductCard(_Strict):
    card_id: str
    card_type: Literal["product"] = "product"
    product_id: str
    manufacturer: str
    sku: str
    original_name: str
    family_id: Optional[str]
    canonical_type: Optional[str]
    instrument_type_id: Optional[str]
    variant_id: Optional[str]
    variant_attributes: list[dict] = []
    aliases: list[dict] = []
    visual_features: list[dict] = []
    part_attributes: list[dict] = []
    dimensions: list[dict] = []
    clinical_function: Optional[dict] = None
    source_facts: list[str] = []               # fact_ids
    source_refs: list[dict] = []
    reference_image_ids: list[str] = []
    extraction_status: dict = {}
    retrieval_text: str = ""
    review_status: str = "pending"
    schema_version: str = TEXT_KB_SCHEMA_VERSION


class FamilyCard(_Strict):
    card_id: str
    card_type: Literal["family"] = "family"
    canonical_name: str
    aliases: list[str] = []
    sub_families: list[dict] = []
    common_visual_features: list[dict] = []
    common_parts: list[str] = []
    common_attributes: list[AttributeSummary] = []
    instrument_type_ids: list[str] = []
    product_ids: list[str] = []
    supporting_fact_ids: list[str] = []
    retrieval_text: str = ""
    review_status: str = "pending"
    schema_version: str = TEXT_KB_SCHEMA_VERSION


class TypeCard(_Strict):
    card_id: str
    card_type: Literal["instrument_type"] = "instrument_type"
    family_id: str
    canonical_name: str
    aliases: list[str] = []
    proposed_aliases: list[dict] = []          # LLM / catalogue names not yet verified
    observed_names: list[dict] = []            # original manufacturer names (product_id, name)
    normalization: dict = {}
    typical_visual_features: list[AttributeSummary] = []
    common_attributes: list[AttributeSummary] = []
    variable_attributes: list[AttributeSummary] = []
    manufacturer_specific_attributes: list[AttributeSummary] = []
    type_statements: list[dict] = []
    clinical_functions: list[dict] = []
    variant_ids: list[str] = []
    product_ids: list[str] = []
    manufacturers: list[str] = []
    reference_image_ids: list[str] = []
    supporting_fact_ids: list[str] = []
    retrieval_text: str = ""
    review_status: str = "pending"
    schema_version: str = TEXT_KB_SCHEMA_VERSION


class VariantCard(_Strict):
    card_id: str
    card_type: Literal["instrument_variant"] = "instrument_variant"
    family_id: str
    instrument_type_id: str
    canonical_name: str
    variant_signature: dict
    variant_attributes: list[dict] = []
    visual_features: list[dict] = []
    product_ids: list[str] = []
    manufacturers: list[str] = []
    reference_image_ids: list[str] = []
    supporting_fact_ids: list[str] = []
    retrieval_text: str = ""
    review_status: str = "pending"
    schema_version: str = TEXT_KB_SCHEMA_VERSION


class CorpusDoc(_Strict):
    document_id: str
    card_id: str
    card_type: str
    family_id: Optional[str]
    instrument_type_id: Optional[str]
    variant_id: Optional[str]
    manufacturers: list[str] = []
    text: str
    product_ids: list[str] = []
    reference_image_ids: list[str] = []
    source_fact_ids: list[str] = []
    review_status: str
    knowledge_version: str
