from typing import Any, Self

from pydantic import BaseModel, ConfigDict


def _attribute_options(attributes: list[dict[str, Any]], slug: str, name: str) -> list[str]:
    """Önce slug'a, bulunamazsa ada göre özelliği bulur; seçenekleri döndürür."""
    for attr in attributes:
        if attr.get("slug") == slug or (not attr.get("slug") and attr.get("name") == name):
            return [str(option) for option in attr.get("options", [])]
    return []


class Product(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    name: str
    status: str
    price: str | None
    categories: list[str]
    tas_turu: list[str]
    olcu: list[str]
    image_urls: list[str]

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Self:
        attributes = data.get("attributes", [])
        return cls(
            id=data["id"],
            name=data["name"],
            status=data["status"],
            price=data.get("price") or None,  # WooCommerce boşken "" gönderir
            categories=[c["name"] for c in data.get("categories", [])],
            tas_turu=_attribute_options(attributes, "pa_tas-turu", "Taş türü"),
            olcu=_attribute_options(attributes, "pa_olcu", "Ölçü"),
            image_urls=[img["src"] for img in data.get("images", [])],
        )
