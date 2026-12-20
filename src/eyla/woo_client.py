import html
import os
from typing import Self

import httpx
from dotenv import load_dotenv

from eyla import timing
from eyla.models import Product
from eyla.text import fold

_REQUIRED_ENV = ("WC_BASE_URL", "WP_USERNAME", "WP_APP_PASSWORD")
TIMEOUT = 30.0  # seconds per request


class WooError(Exception):
    """A clear, readable error raised while talking to WooCommerce."""


def _existing_term_id(response: httpx.Response) -> int | None:
    """The id of the tag WooCommerce reports as already existing (400 term_exists), if any."""
    try:
        body = response.json()
        if response.status_code == 400 and body.get("code") == "term_exists":
            return int(body["data"]["resource_id"])
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


class WooClient:
    """Client for the WooCommerce REST API. Reads via GET; the writes are update_content, update_meta and create_tag."""

    def __init__(self, base_url: str, username: str, app_password: str, timeout: float = TIMEOUT) -> None:
        self._base_url = base_url.rstrip("/")
        self._username = username
        self._app_password = app_password
        self._timeout = timeout
        self._http = httpx.Client(
            base_url=self._base_url,
            auth=httpx.BasicAuth(username, app_password),
            timeout=timeout,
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

    def update_content(
        self,
        product_id: int,
        description: str,
        short_description: str,
        meta_data: list[dict[str, str]],
        tag_ids: list[int] | None = None,
    ) -> None:
        """PUT /products/<id> with ONLY description, short_description, meta_data ({"key", "value"} items)
        and, when given, tags."""
        body: dict[str, object] = {
            "description": description, "short_description": short_description, "meta_data": meta_data,
        }
        if tag_ids is not None:
            body["tags"] = [{"id": tag_id} for tag_id in tag_ids]
        self._put(product_id, body)

    def find_tag(self, name: str) -> int | None:
        """The id of the tag whose name equals `name` (case-insensitive, exact), or None. Read-only."""
        wanted = fold(name)
        for tag in self._get("/wp-json/wc/v3/products/tags", search=name, per_page=100).json():
            if fold(html.unescape(tag["name"])) == wanted:
                return int(tag["id"])
        return None

    def create_tag(self, name: str) -> int:
        """POST /products/tags. If the tag appeared in the meantime, WooCommerce answers with its id."""
        try:
            with timing.call("woo POST", "tag"):
                response = self._http.post("/wp-json/wc/v3/products/tags", json={"name": name})
                response.raise_for_status()
        except httpx.HTTPStatusError as e:
            existing = _existing_term_id(e.response)
            if existing is not None:
                return existing
            raise WooError(f"HTTP {e.response.status_code} while creating a tag") from None
        except httpx.TimeoutException as e:
            raise WooError(f"{self._timed_out(e)} while creating a tag") from None
        except httpx.RequestError as e:
            raise WooError(f"Connection error: {type(e).__name__}") from None
        return int(response.json()["id"])

    def update_meta(
        self, product_id: int, meta_data: list[dict[str, str]], tag_ids: list[int] | None = None
    ) -> None:
        """PUT /products/<id> with ONLY meta_data (and tags, when given): the texts are not part of the request."""
        body: dict[str, object] = {"meta_data": meta_data}
        if tag_ids is not None:
            body["tags"] = [{"id": tag_id} for tag_id in tag_ids]
        self._put(product_id, body)

    def update_image_alt(self, media_id: int, alt_text: str) -> None:
        """POST /wp/v2/media/<id> with ONLY alt_text (the WordPress media library, not WooCommerce)."""
        try:
            with timing.call("woo POST", f"image {media_id} alt"):
                self._http.post(f"/wp-json/wp/v2/media/{media_id}", json={"alt_text": alt_text}).raise_for_status()
        except httpx.HTTPStatusError as e:
            raise WooError(f"HTTP {e.response.status_code} while writing an image alt text") from None
        except httpx.TimeoutException as e:
            raise WooError(f"{self._timed_out(e)} while writing an image alt text") from None
        except httpx.RequestError as e:
            raise WooError(f"Connection error: {type(e).__name__}") from None

    def _put(self, product_id: int, body: dict[str, object]) -> None:
        try:
            with timing.call("woo PUT", f"product {product_id} ({', '.join(body)})"):
                self._http.put(f"/wp-json/wc/v3/products/{product_id}", json=body).raise_for_status()
        except httpx.HTTPStatusError as e:
            raise WooError(f"HTTP {e.response.status_code} while writing texts") from None
        except httpx.TimeoutException as e:
            raise WooError(
                f"{self._timed_out(e)} while writing texts; they may or may not have been saved, check the product"
            ) from None
        except httpx.RequestError as e:
            raise WooError(f"Connection error: {type(e).__name__}") from None

    def _get(self, path: str, **params: str | int) -> httpx.Response:
        try:
            with timing.call("woo GET", path.removeprefix("/wp-json/wc/v3/")):
                response = self._http.get(path, params=params)
                response.raise_for_status()
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            hint = {401: "invalid credentials", 403: "forbidden", 404: "address not found"}.get(code, "")
            raise WooError(f"HTTP {code} {hint}".strip()) from None
        except httpx.TimeoutException as e:
            raise WooError(self._timed_out(e)) from None
        except httpx.RequestError as e:
            raise WooError(f"Connection error: {type(e).__name__}") from None
        return response

    def _timed_out(self, error: httpx.TimeoutException) -> str:
        return f"Connection error: no response within {self._timeout:g} seconds ({type(error).__name__})"

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
