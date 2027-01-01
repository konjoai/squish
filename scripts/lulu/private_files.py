"""Temporary download links for print files kept in a private GitHub release.

An order file names such a file as ``github-release://OWNER/REPO/RELEASE NAME/FILE``. Lulu cannot
log in to GitHub, so each one is swapped for a signed link, which works for about five minutes,
just before Lulu needs it. Drafts work too, and are only visible to people who can edit the repo.
"""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from dataclasses import replace
from typing import Any

from orders import PRIVATE_PREFIX, Book, Order, OrderError

API = "https://api.github.com"
TIMEOUT_SECONDS = 30
PAGE_SIZE = 100


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class PrivateFiles:
    """Turns ``github-release://`` names into signed links, using the ``gh`` login."""

    def __init__(self) -> None:
        self._opener = urllib.request.build_opener(_NoRedirect)
        self._token = ""
        self._assets: dict[str, dict[str, int]] = {}

    def book(self, book: Book) -> Book:
        """Return the book with links that Lulu can open."""
        return replace(
            book, interior_url=self.link(book.interior_url), cover_url=self.link(book.cover_url)
        )

    def order(self, order: Order) -> Order:
        """Return the order with links that Lulu can open."""
        return replace(order, books=tuple(self.book(book) for book in order.books))

    def link(self, url: str) -> str:
        """Return a fresh signed link, or the URL itself if it is already public."""
        if not url.startswith(PRIVATE_PREFIX):
            return url
        owner, repo, release, name = url.removeprefix(PRIVATE_PREFIX).split("/")
        place = f"{owner}/{repo}"
        asset_id = self._release_assets(place, release).get(name)
        if asset_id is None:
            raise OrderError(f"There is no file {name} in the release {release} of {place}")
        path = f"/repos/{place}/releases/assets/{asset_id}"
        try:
            with self._open(path, "application/octet-stream"):
                raise OrderError(f"GitHub gave no download link for {name}")
        except urllib.error.HTTPError as exc:
            location = exc.headers.get("Location")
            if exc.code != 302 or not location:
                raise OrderError(f"GitHub gave no download link for {name}: {exc}") from exc
            return location

    def _release_assets(self, place: str, release: str) -> dict[str, int]:
        key = f"{place}/{release}"
        if key not in self._assets:
            found = [
                item for item in self._pages(f"/repos/{place}/releases") if item["name"] == release
            ]
            if len(found) != 1:
                raise OrderError(f"Expected one release called {release} in {place}: {len(found)}")
            assets = self._pages(f"/repos/{place}/releases/{found[0]['id']}/assets")
            self._assets[key] = {asset["name"]: asset["id"] for asset in assets}
        return self._assets[key]

    def _pages(self, path: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page = 1
        while len(items) == (page - 1) * PAGE_SIZE:
            try:
                with self._open(
                    f"{path}?per_page={PAGE_SIZE}&page={page}", "application/json"
                ) as response:
                    items += json.load(response)
            except urllib.error.HTTPError as exc:
                raise OrderError(f"GitHub refused {path}: {exc}") from exc
            page += 1
        return items

    def _open(self, path: str, accept: str) -> Any:
        headers = {"Authorization": f"Bearer {self._login()}", "Accept": accept}
        try:
            return self._opener.open(
                urllib.request.Request(API + path, headers=headers), timeout=TIMEOUT_SECONDS
            )
        except urllib.error.HTTPError:
            raise
        except OSError as exc:
            raise OrderError(f"Could not reach GitHub: {exc}") from exc

    def _login(self) -> str:
        if not self._token:
            try:
                done = subprocess.run(
                    ["gh", "auth", "token"], capture_output=True, text=True, check=True
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise OrderError("Private files need the GitHub CLI: run gh auth login") from exc
            self._token = done.stdout.strip()
        return self._token
