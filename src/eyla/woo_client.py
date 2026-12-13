import os
from typing import Self

import httpx
from dotenv import load_dotenv

from eyla.models import Product

_REQUIRED_ENV = ("WC_BASE_URL", "WP_USERNAME", "WP_APP_PASSWORD")


class WooError(Exception):
    """A clear, readable error raised while talking to WooCommerce."""


class WooClient:
    """Client for the WooCommerce REST API. Reads via GET; writes are update_texts and update_content."""

    def __init__(self, base_url: str, username: str, app_password: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._username = username
        self._app_password = app_password
        self._http = httpx.Client(
            base_url=self._base_url,
            auth=httpx.BasicAuth(username, app_password),
            timeout=30.0,
        )

    def __repr__(self) -> str:  # equivalent of toString(); no password
        return f"WooClient(base_url={self._base_url!r})"

    @classmethod
    def from_env(cls) -> Self:
        load_dotenv()
        missing = [key for key in _REQUIRED_ENV if not os.getenv(key)]
        if missing:
            raise WooError(f"Missing variable(s) in .env: {', '.join(missing)}")
        return cls(*(os.environ[key] for key in _REQUIRED_ENV))

    def list_products(self) -> list[Product]:
        return self._list_products(status="any")

    def list_draft_products(self) -> list[Product]:
        """Every product with status=draft, oldest id first, across all pages."""
        return self._list_products(status="draft", orderby="id", order="asc")

    def _list_products(self, **filters: str) -> list[Product]:
        products: list[Product] = []
        page, total_pages = 1, 1
        while page <= total_pages:
            response = self._get("/wp-json/wc/v3/products", per_page=100, page=page, **filters)
            total_pages = int(response.headers.get("X-WP-TotalPages", 1))
            products.extend(Product.from_api(item) for item in response.json())
            page += 1
        return products

    def get_product(self, product_id: int) -> Product:
        return Product.from_api(self._get(f"/wp-json/wc/v3/products/{product_id}").json())

    def update_texts(self, product_id: int, description: str, short_description: str) -> None:
        """PUT /products/<id> with ONLY description and short_description."""
        self._put(product_id, {"description": description, "short_description": short_description})

    def update_content(
        self, product_id: int, description: str, short_description: str, meta_data: list[dict[str, str]]
    ) -> None:
        """One PUT with description, short_description and meta_data ({"key", "value"} items) only."""
        self._put(product_id, {
            "description": description, "short_description": short_description, "meta_data": meta_data,
        })

    def _put(self, product_id: int, body: dict[str, object]) -> None:
        try:
            self._http.put(f"/wp-json/wc/v3/products/{product_id}", json=body).raise_for_status()
        except httpx.HTTPStatusError as e:
            raise WooError(f"HTTP {e.response.status_code} while writing texts") from None
        except httpx.RequestError as e:
            raise WooError(f"Connection error: {type(e).__name__}") from None

    def _get(self, path: str, **params: str | int) -> httpx.Response:
        try:
            response = self._http.get(path, params=params)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            hint = {401: "invalid credentials", 403: "forbidden", 404: "address not found"}.get(code, "")
            raise WooError(f"HTTP {code} {hint}".strip()) from None
        except httpx.RequestError as e:
            raise WooError(f"Connection error: {type(e).__name__}") from None
        return response

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
