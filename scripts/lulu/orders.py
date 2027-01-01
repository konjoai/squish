"""Read and check an order file before anything is sent to Lulu."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from lulu_client import LineItem

SHIPPING_LEVELS = frozenset(
    {"MAIL", "PRIORITY_MAIL", "GROUND_HD", "GROUND_BUS", "GROUND", "EXPEDITED", "EXPRESS"}
)
ORDER_FIELDS = frozenset({"external_id", "contact_email", "shipping_level", "ship_to", "books"})
ADDRESS_FIELDS = frozenset({"name", "street1", "city", "postcode", "country_code", "phone_number"})
OPTIONAL_ADDRESS_FIELDS = frozenset(
    {"street2", "state_code", "email", "organization", "is_business", "recipient_tax_id"}
)
BOOK_FIELDS = frozenset(
    {"title", "pod_package_id", "page_count", "quantity", "interior_url", "cover_url"}
)
PRIVATE_PREFIX = "github-release://"
# Lulu's documented pattern.
PHONE = re.compile(r"\+?[\d\s\-./()]{8,20}")


class OrderError(ValueError):
    """An order file is incomplete or wrong."""


@dataclass(frozen=True)
class Book:
    """One title in an order, with public links to its print files."""

    title: str
    pod_package_id: str
    page_count: int
    quantity: int
    interior_url: str
    cover_url: str

    def line_item(self) -> LineItem:
        """Return what Lulu needs to price this book."""
        return LineItem(self.pod_package_id, self.page_count, self.quantity)

    def payload(self) -> dict[str, Any]:
        """Return what Lulu needs to print this book."""
        return {
            "title": self.title,
            "quantity": self.quantity,
            "page_count": self.page_count,
            "printable_normalization": {
                "pod_package_id": self.pod_package_id,
                "interior": {"source_url": self.interior_url},
                "cover": {"source_url": self.cover_url},
            },
        }


@dataclass(frozen=True)
class Order:
    """Books going to one address. ``external_id`` is our own order number."""

    external_id: str
    contact_email: str
    shipping_level: str
    ship_to: dict[str, Any]
    books: tuple[Book, ...]

    def payload(self) -> dict[str, Any]:
        """Return the JSON object that creates this print job."""
        return {
            "external_id": self.external_id,
            "contact_email": self.contact_email,
            "shipping_level": self.shipping_level,
            "shipping_address": self.ship_to,
            "line_items": [book.payload() for book in self.books],
        }


def load_order(path: Path) -> Order:
    """Read an order file, raising ``OrderError`` if any part of it is unusable."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise OrderError(f"Could not read {path}: {exc}") from exc
    _check_fields("order", data, ORDER_FIELDS)
    for name in ("external_id", "contact_email"):
        _check_text("order", name, data[name])
    _check_text("order", "shipping_level", data["shipping_level"])
    if data["shipping_level"] not in SHIPPING_LEVELS:
        raise OrderError(f"shipping_level must be one of {', '.join(sorted(SHIPPING_LEVELS))}")
    _check_address(data["ship_to"])
    if not isinstance(data["books"], list) or not data["books"]:
        raise OrderError("books must list at least one book")
    books = tuple(_book(number, entry) for number, entry in enumerate(data["books"], 1))
    return Order(**{**data, "books": books})


def _check_address(address: Any) -> None:
    _check_fields("ship_to", address, ADDRESS_FIELDS, OPTIONAL_ADDRESS_FIELDS)
    for name in address.keys() - {"is_business"}:
        _check_text("ship_to", name, address[name])
    if not isinstance(address.get("is_business", False), bool):
        raise OrderError("ship_to: is_business must be true or false")
    if not PHONE.fullmatch(address["phone_number"]):
        raise OrderError("ship_to: phone_number must be 8 to 20 digits, spaces or dashes")


def _book(number: int, entry: Any) -> Book:
    where = f"book {number}"
    _check_fields(where, entry, BOOK_FIELDS)
    for name in ("title", "pod_package_id", "interior_url", "cover_url"):
        _check_text(where, name, entry[name])
    for name in ("interior_url", "cover_url"):
        private = entry[name].startswith(PRIVATE_PREFIX) and entry[name].count("/") == 5
        if not private and not entry[name].startswith("https://"):
            raise OrderError(
                f"{where}: {name} must start with https:// "
                f"or look like {PRIVATE_PREFIX}OWNER/REPO/RELEASE/FILE"
            )
    for name in ("page_count", "quantity"):
        if type(entry[name]) is not int or entry[name] < 1:
            raise OrderError(f"{where}: {name} must be a whole number, 1 or more")
    return Book(**entry)


def _check_fields(
    where: str, data: Any, required: frozenset[str], optional: frozenset[str] = frozenset()
) -> None:
    if not isinstance(data, dict):
        raise OrderError(f"{where}: expected a set of named fields")
    if missing := required - data.keys():
        raise OrderError(f"{where}: missing {', '.join(sorted(missing))}")
    if unknown := data.keys() - required - optional:
        raise OrderError(f"{where}: unknown {', '.join(sorted(map(str, unknown)))}")


def _check_text(where: str, name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise OrderError(f"{where}: {name} must be text; put numbers in quotes")
