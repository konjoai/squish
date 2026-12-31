"""Load titles, page counts and bundles from bundles.yaml."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from lulu_client import LineItem


class CatalogError(ValueError):
    """bundles.yaml is missing something needed to price a bundle."""


@dataclass(frozen=True)
class Title:
    """A printable book. ``estimated`` marks a page count that is not confirmed."""

    name: str
    pod_package_id: str
    pages: int
    estimated: bool


@dataclass(frozen=True)
class Bundle:
    """Books sold together at one price, one copy of each."""

    name: str
    price: Decimal
    titles: tuple[Title, ...]

    @property
    def pages(self) -> int:
        """Total interior pages across the bundle."""
        return sum(title.pages for title in self.titles)

    @property
    def estimated(self) -> bool:
        """Whether any page count in the bundle is an estimate."""
        return any(title.estimated for title in self.titles)

    def line_items(self) -> list[LineItem]:
        """Return the Lulu order lines for one bundle."""
        return [LineItem(title.pod_package_id, title.pages) for title in self.titles]


def load_bundles(path: Path) -> list[Bundle]:
    """Read every bundle, resolving titles, packages and page estimates."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        titles = {key: _title(key, data) for key in data["titles"]}
        return [
            Bundle(
                name=entry["name"],
                price=Decimal(entry["price"]),
                titles=tuple(titles[key] for key in entry["titles"]),
            )
            for entry in data["bundles"]
        ]
    except KeyError as exc:
        raise CatalogError(f"{path.name} refers to {exc}, which is not defined") from exc


def _title(key: str, data: Mapping[str, Any]) -> Title:
    entry = data["titles"][key]
    pages, estimated = _pages(key, data["titles"])
    return Title(entry["name"], data["packages"][entry["package"]], pages, estimated)


def _pages(key: str, titles: Mapping[str, Any]) -> tuple[int, bool]:
    """Return a page count and whether it is an estimate.

    A combined book is estimated as
    sum(source books) - repeated_pages_per_book * (number of source books - 1).
    """
    entry = titles[key]
    if "estimate" in entry:
        sources = entry["estimate"]["from"]
        repeated = entry["estimate"]["repeated_pages_per_book"] * (len(sources) - 1)
        return sum(_pages(source, titles)[0] for source in sources) - repeated, True
    if entry["pages"] is not None:
        return entry["pages"], False
    if "estimated_pages" not in entry:
        raise CatalogError(f"{key} has no page count; add pages or estimated_pages")
    return entry["estimated_pages"], True
