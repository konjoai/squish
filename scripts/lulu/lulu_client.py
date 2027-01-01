"""Read-only client for the Lulu Print API.

Only authentication and cost-calculation calls are possible:
``LuluClient`` refuses every other path, so it cannot create or pay for an order.
Ordering lives in ``order_client.py``, which pricing never imports.
"""

from __future__ import annotations

import base64
import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

BASE_URL = "https://api.lulu.com"
TOKEN_PATH = "/auth/realms/glasstree/protocol/openid-connect/token"
COST_PATH = "/print-job-cost-calculations/"
READ_ONLY_PATHS = frozenset({TOKEN_PATH, COST_PATH})
TIMEOUT_SECONDS = 30
TOKEN_MARGIN_SECONDS = 30
DEFAULT_TOKEN_SECONDS = 300
PRODUCTION_KEY_NAMES = ("LULU_CLIENT_KEY", "LULU_CLIENT_SECRET")
FULFILLMENT_FEE = "FULFILLMENT_FEE"
# Answers that prove Lulu did not act on the request. A 408 or 409 does not.
REFUSED_CODES = frozenset({400, 401, 403, 404, 422, 429})


class LuluError(RuntimeError):
    """A Lulu call failed, was refused, or returned something unusable."""


class LuluRefused(LuluError):
    """Lulu turned the request down, so it had no effect."""


@dataclass(frozen=True)
class Credentials:
    """Lulu API key pair. Both values are hidden from ``repr``."""

    key: str = field(repr=False)
    secret: str = field(repr=False)


@dataclass(frozen=True)
class LineItem:
    """One title in an order."""

    pod_package_id: str
    page_count: int
    quantity: int = 1

    def payload(self) -> dict[str, Any]:
        """Return the JSON object Lulu expects for this line."""
        return {
            "pod_package_id": self.pod_package_id,
            "page_count": self.page_count,
            "quantity": self.quantity,
        }


@dataclass(frozen=True)
class CostQuote:
    """Cost of an order. Every part excludes tax except ``tax`` and ``total``."""

    currency: str
    print_cost: Decimal
    shipping: Decimal
    fulfillment: Decimal
    other_fees: Decimal
    tax: Decimal
    total: Decimal
    address_warnings: tuple[str, ...] = ()


def load_credentials(
    env_file: Path,
    environ: Mapping[str, str] = os.environ,
    names: tuple[str, str] = PRODUCTION_KEY_NAMES,
) -> Credentials:
    """Read the key pair from the environment, falling back to ``env_file``."""
    values = _read_env_file(env_file)
    found = {name: environ.get(name) or values.get(name, "") for name in names}
    missing = [name for name in names if not found[name]]
    if missing:
        raise LuluError(f"Missing {', '.join(missing)}: set them in {env_file}")
    return Credentials(key=found[names[0]], secret=found[names[1]])


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        if separator and not name.startswith("#"):
            values[name.strip()] = value.strip().strip("\"'")
    return values


def parse_quote(data: Mapping[str, Any]) -> CostQuote:
    """Convert a cost-calculation response into a ``CostQuote``.

    Lulu reports the fulfillment fee both in ``fulfillment_cost`` and in ``fees``;
    it is counted once here.
    """
    try:
        fees = data.get("fees") or []
        listed = [f for f in fees if f["fee_type"] == FULFILLMENT_FEE]
        fulfillment = [data["fulfillment_cost"]] if data.get("fulfillment_cost") else listed
        quote = CostQuote(
            currency=data["currency"],
            print_cost=_sum_excl_tax(data["line_item_costs"]),
            shipping=_sum_excl_tax([data["shipping_cost"]]),
            fulfillment=_sum_excl_tax(fulfillment),
            other_fees=_sum_excl_tax([f for f in fees if f["fee_type"] != FULFILLMENT_FEE]),
            tax=Decimal(data["total_tax"]),
            total=Decimal(data["total_cost_incl_tax"]),
            address_warnings=address_warnings(data),
        )
    except (KeyError, TypeError, InvalidOperation) as exc:
        raise LuluError(f"Unexpected cost response from Lulu: {exc!r}") from exc
    if not quote.total.is_finite():
        raise LuluError(f"Lulu returned a total of {quote.total}")
    _warn_if_unbalanced(quote)
    return quote


def address_warnings(data: Mapping[str, Any]) -> tuple[str, ...]:
    """Return what Lulu says is wrong with, or changed in, the shipping address."""
    found = (data.get("shipping_address") or {}).get("warnings") or []
    warnings = [found] if isinstance(found, dict) else found
    return tuple(str(w.get("message") or w) if isinstance(w, dict) else str(w) for w in warnings)


def _sum_excl_tax(costs: list[Mapping[str, Any]]) -> Decimal:
    return sum((Decimal(cost["total_cost_excl_tax"]) for cost in costs), Decimal("0"))


def _warn_if_unbalanced(quote: CostQuote) -> None:
    parts = quote.print_cost + quote.shipping + quote.fulfillment + quote.other_fees + quote.tax
    if abs(parts - quote.total) > Decimal("0.02"):
        log.warning("Lulu cost parts add up to %s but the total is %s", parts, quote.total)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so credentials never reach another address."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        """Return no follow-up request, which surfaces the redirect as an error."""
        return None


class LuluClient:
    """Minimal client limited to ``READ_ONLY_PATHS``."""

    def __init__(self, credentials: Credentials, base_url: str = BASE_URL) -> None:
        self._credentials = credentials
        self._base_url = base_url
        self._token = ""
        self._token_expires = 0.0
        self._opener = urllib.request.build_opener(_NoRedirect)

    def calculate_cost(
        self, items: list[LineItem], address: Mapping[str, str], shipping_option: str
    ) -> CostQuote:
        """Price an order without creating it."""
        payload = {
            "line_items": [item.payload() for item in items],
            "shipping_address": dict(address),
            "shipping_option": shipping_option,
        }
        return parse_quote(self._call("POST", COST_PATH, payload))

    def _call(self, method: str, path: str, payload: Mapping[str, Any] | None = None) -> Any:
        """Send an authenticated JSON request, logging in again when the token is old."""
        if time.monotonic() >= self._token_expires:
            self._log_in()
        headers = {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}
        body = None if payload is None else json.dumps(payload).encode()
        return self._send(method, path, body, headers)

    def _log_in(self) -> None:
        pair = f"{self._credentials.key}:{self._credentials.secret}".encode()
        headers = {
            "Authorization": f"Basic {base64.b64encode(pair).decode()}",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        data = self._send("POST", TOKEN_PATH, b"grant_type=client_credentials", headers)
        token = data.get("access_token") if isinstance(data, dict) else None
        if not token:
            raise LuluError("Lulu's token response had no access_token")
        lifetime = data.get("expires_in", DEFAULT_TOKEN_SECONDS)
        self._token = token
        self._token_expires = time.monotonic() + lifetime - TOKEN_MARGIN_SECONDS

    def _allows(self, method: str, path: str) -> bool:
        return method == "POST" and path in READ_ONLY_PATHS

    def _send(self, method: str, path: str, body: bytes | None, headers: Mapping[str, str]) -> Any:
        if not self._allows(method, path.partition("?")[0]):
            raise LuluError(f"Refusing to call {method} {path}: {type(self).__name__} may not")
        request = urllib.request.Request(
            self._base_url + path,
            data=body,
            headers={**headers, "Accept": "application/json", "User-Agent": "lulu-tools/1.0"},
            method=method,
        )
        try:
            with self._opener.open(request, timeout=TIMEOUT_SECONDS) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            kind = LuluRefused if exc.code in REFUSED_CODES else LuluError
            raise kind(f"Lulu returned HTTP {exc.code} for {path}: {_detail(exc)}") from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise LuluError(f"Could not read a Lulu response for {path}: {exc!r}") from exc


def _detail(error: urllib.error.HTTPError) -> str:
    try:
        return error.read().decode("utf-8", "replace")[:500]
    except (OSError, http.client.HTTPException) as exc:
        log.warning("Could not read the details of an HTTP %s error: %r", error.code, exc)
        return "no details"
