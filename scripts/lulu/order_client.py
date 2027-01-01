"""Lulu client that can check print files and create, track and cancel print jobs."""

from __future__ import annotations

import re
import time
import urllib.parse
from collections.abc import Callable
from typing import Any

from lulu_client import LuluClient, LuluError
from orders import Book, Order

SANDBOX_URL = "https://api.sandbox.lulu.com"
SANDBOX_KEY_NAMES = ("LULU_SANDBOX_CLIENT_KEY", "LULU_SANDBOX_CLIENT_SECRET")
ORDER_CALLS = {
    "GET": re.compile(r"/(print-jobs|validate-interior|validate-cover)/(\d+/)?"),
    "POST": re.compile(r"/(print-jobs|validate-interior|validate-cover|cover-dimensions)/"),
    "PUT": re.compile(r"/print-jobs/\d+/status/"),
}
CHECK_FINISHED = frozenset({"NORMALIZED", "ERROR"})
# Lulu lists VALIDATED as final, but also as the step before NORMALIZED. Wait this many looks
# for the later answer before accepting it.
VALIDATED_LOOKS = 6
# A dead job does not stop the same order number from being used again.
DEAD_JOBS = frozenset({"CANCELED", "REJECTED"})
POLL_SECONDS = 5
POLL_LIMIT_SECONDS = 600


class OrderClient(LuluClient):
    """Client for real print jobs. ``POST /print-jobs/`` costs money on production."""

    def _allows(self, method: str, path: str) -> bool:
        pattern = ORDER_CALLS.get(method)
        ordering = pattern is not None and pattern.fullmatch(path) is not None
        return ordering or super()._allows(method, path)

    def cover_size(self, book: Book) -> tuple[float, float]:
        """Return the width and height in inches that Lulu wants for the cover wrap."""
        data = self._call(
            "POST",
            "/cover-dimensions/",
            {
                "pod_package_id": book.pod_package_id,
                "interior_page_count": book.page_count,
                "unit": "inch",
            },
        )
        width, height = _field(data, "width"), _field(data, "height")
        try:
            return float(width), float(height)
        except (TypeError, ValueError) as exc:
            raise LuluError(f"Lulu gave an unusable cover size: {width} x {height}") from exc

    def check_interior(self, book: Book, sleep: Callable[[float], None] = time.sleep) -> list[str]:
        """Have Lulu check the interior file. Return its problems, or an empty list."""
        payload = {"source_url": book.interior_url, "pod_package_id": book.pod_package_id}
        result = self._check_file("/validate-interior/", payload, sleep)
        problems = _problems(result)
        pages = result.get("page_count")
        if not problems and str(pages) != str(book.page_count):
            found = "an unknown number of" if pages is None else pages
            problems.append(f"the file has {found} pages but the order says {book.page_count}")
        return problems

    def check_cover(self, book: Book, sleep: Callable[[float], None] = time.sleep) -> list[str]:
        """Have Lulu check the cover file. Return its problems, or an empty list."""
        payload = {
            "source_url": book.cover_url,
            "pod_package_id": book.pod_package_id,
            "interior_page_count": book.page_count,
        }
        return _problems(self._check_file("/validate-cover/", payload, sleep))

    def find_job(self, external_id: str) -> dict[str, Any] | None:
        """Return the live job that already uses this order number, if there is one."""
        query = urllib.parse.urlencode({"search": external_id, "page_size": 100})
        data = self._call("GET", f"/print-jobs/?{query}")
        for job in _field(data, "results"):
            if job.get("external_id") == external_id and job_status(job) not in DEAD_JOBS:
                return job
        if data.get("next"):
            raise LuluError(f"Too many jobs match {external_id}; use a more specific order number")
        return None

    def create_job(self, order: Order) -> dict[str, Any]:
        """Create the print job. It is never retried, so it cannot be ordered twice."""
        return self._call("POST", "/print-jobs/", order.payload())

    def get_job(self, job_id: int) -> dict[str, Any]:
        """Return a print job with its status, costs and tracking."""
        return self._call("GET", f"/print-jobs/{job_id}/")

    def cancel_job(self, job_id: int) -> dict[str, Any]:
        """Cancel a print job. Lulu refuses once production has started."""
        return self._call("PUT", f"/print-jobs/{job_id}/status/", {"name": "CANCELED"})

    def _check_file(
        self, path: str, payload: dict[str, Any], sleep: Callable[[float], None]
    ) -> dict[str, Any]:
        check_id = _field(self._call("POST", path, payload), "id")
        validated = 0
        for _ in range(POLL_LIMIT_SECONDS // POLL_SECONDS):
            result = self._call("GET", f"{path}{check_id}/")
            status = _field(result, "status")
            validated += status == "VALIDATED"
            if status in CHECK_FINISHED or validated == VALIDATED_LOOKS:
                return result
            sleep(POLL_SECONDS)
        raise LuluError(f"Lulu did not finish checking {payload['source_url']} in time")


def job_status(job: dict[str, Any]) -> str:
    """Return a print job's status name."""
    return _field(_field(job, "status"), "name")


def _problems(result: dict[str, Any]) -> list[str]:
    errors = result.get("errors") or []
    if not errors and result["status"] == "ERROR":
        errors = ["Lulu rejected the file without a reason"]
    return [str(error) for error in (errors if isinstance(errors, list) else [errors])]


def _field(data: Any, name: str) -> Any:
    if not isinstance(data, dict) or name not in data:
        raise LuluError(f"Lulu's response had no {name}")
    return data[name]
