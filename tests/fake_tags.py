"""A tag catalogue for fake WooCommerce clients: find_tag / create_tag over an in-memory dict."""

from eyla.text import fold


class FakeTagCatalogue:
    def __init__(self, existing: dict[str, int] | None = None) -> None:
        self.tags: dict[str, int] = dict(existing or {})
        self.created: list[str] = []
        self.lookups: list[str] = []

    def find_tag(self, name: str) -> int | None:
        self.lookups.append(name)
        return next((tag_id for tag, tag_id in self.tags.items() if fold(tag) == fold(name)), None)

    def create_tag(self, name: str) -> int:
        self.created.append(name)
        self.tags[name] = max(self.tags.values(), default=100) + 1
        return self.tags[name]

    def names(self, tag_ids: list[int] | None) -> list[str]:
        by_id = {tag_id: name for name, tag_id in self.tags.items()}
        return [by_id[i] for i in tag_ids or []]
