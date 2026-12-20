import html
from typing import Any, Self

from pydantic import BaseModel, ConfigDict

# Meta key -> field name. Other _yoast_* keys are never read.
_YOAST_FIELDS = {
    "_yoast_wpseo_focuskw": "focus_keyphrase",
    "_yoast_wpseo_title": "seo_title",
    "_yoast_wpseo_metadesc": "meta_description",
}


def _attribute_options(attributes: list[dict[str, Any]], slug: str) -> list[str]:
    """Return the options of a global attribute, matched by slug. The API sends term names HTML-escaped.

    WooCommerce prefixes global attribute slugs with "pa_", so both forms are accepted.
    """
    for attr in attributes:
        if attr.get("slug") in (slug, f"pa_{slug}"):
            return [html.unescape(str(option)) for option in attr.get("options", [])]
    return []


class ProductImage(BaseModel):
    """One product image: the media id, its URL and the alt text stored in the media library."""

    model_config = ConfigDict(frozen=True)

    id: int
    src: str
    alt: str = ""


class Product(BaseModel):
    """Read-only snapshot of a WooCommerce product."""

    model_config = ConfigDict(frozen=True)

    id: int
    name: str
    status: str
    price: str | None
    categories: list[str]
    stone_types: list[str]
    metal: list[str] = []
    pearl_size: list[str] = []
    stone_size: list[str] = []
    bracelet_sizes: list[str]
    necklace_lengths: list[str]
    earring_lengths: list[str] = []
    ring_sizes: list[str] = []
    clasp_types: list[str]
    extension_chain: list[str]
    image_urls: list[str]
    images: list[ProductImage] = []  # same images as image_urls, with media ids and alt texts
    description: str = ""
    short_description: str = ""
    date_modified: str = ""
    tags: list[str] = []
    meta_keys: list[str] = []
    eyla_generated: str | None = None  # raw value of the "_eyla_generated" meta, if any
    yoast: dict[str, str] = {}  # Yoast field name -> stored value

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Self:
        attributes = data.get("attributes", [])
        return cls(
            id=data["id"],
            name=html.unescape(data["name"]),
            status=data["status"],
            price=data.get("price") or None,  # WooCommerce sends "" when empty
            categories=[html.unescape(c["name"]) for c in data.get("categories", [])],
            # Slugs are the store's own identifiers, so they stay in Turkish.
            stone_types=_attribute_options(attributes, "tas-turu"),
            metal=_attribute_options(attributes, "metal"),
            pearl_size=_attribute_options(attributes, "inci-boyutu"),
            stone_size=_attribute_options(attributes, "tas-boyutu"),
            bracelet_sizes=_attribute_options(attributes, "bileklik-olcusu"),
            necklace_lengths=_attribute_options(attributes, "kolye-boyu"),
            earring_lengths=_attribute_options(attributes, "kupe-boyu"),
            ring_sizes=_attribute_options(attributes, "yuzuk-olcusu"),
            clasp_types=_attribute_options(attributes, "kilit-turu"),
            extension_chain=_attribute_options(attributes, "uzatma-zinciri"),
            image_urls=[img["src"] for img in data.get("images", [])],
            images=[
                ProductImage(id=img["id"], src=img["src"], alt=html.unescape(img.get("alt") or ""))
                for img in data.get("images", [])
                if img.get("id") and img.get("src")  # an image without a media id cannot get an alt text
            ],
            description=data.get("description") or "",
            short_description=data.get("short_description") or "",
            date_modified=data.get("date_modified") or "",
            tags=[html.unescape(t["name"]) for t in data.get("tags", [])],
            meta_keys=[m["key"] for m in data.get("meta_data", []) if "key" in m],
            eyla_generated=next(
                (str(m.get("value", "")) for m in data.get("meta_data", []) if m.get("key") == "_eyla_generated"),
                None,
            ),
            yoast={
                _YOAST_FIELDS[m["key"]]: str(m.get("value") or "")
                for m in data.get("meta_data", [])
                if m.get("key") in _YOAST_FIELDS and m.get("value")
            },
        )