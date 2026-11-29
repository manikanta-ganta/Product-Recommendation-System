#!/usr/bin/env python3
"""Audit product image URLs and write a machine-readable verification report.

Uses only the Python standard library. A URL is marked VALID only when an HTTP
GET succeeds and the response body begins with a recognized image signature.
403/429/5xx and network failures are INCONCLUSIVE, not automatically broken.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

IMAGE_SIGNATURES = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"RIFF", "image/webp"),  # Further checked for WEBP at bytes 8-12.
)

def detect_image_type(data: bytes) -> str | None:
    for signature, mime in IMAGE_SIGNATURES:
        if data.startswith(signature):
            if mime == "image/webp":
                return mime if data[8:12] == b"WEBP" else None
            return mime
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (b"avif", b"avis"):
        return "image/avif"
    sample = data.lstrip()
    if sample.startswith(b"<svg") or (
        sample.startswith(b"<?xml") and re.search(rb"<svg\b", sample, re.I)
    ):
        return "image/svg+xml"
    return None

def audit_one(row: dict[str, str], timeout: float) -> dict[str, str]:
    url = (row.get("image_url") or "").strip()
    result = {
        "product_id": row.get("product_id", ""),
        "product_name": row.get("product_name", ""),
        "image_url": url,
        "match_status": row.get("match_status", ""),
        "audit_status": "BROKEN",
        "http_status": "",
        "content_type": "",
        "detected_image_type": "",
        "final_url": "",
        "note": "",
    }
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        result["note"] = "Missing or invalid HTTP(S) URL"
        return result

    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; ProductImageAudit/1.0)",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            "Range": "bytes=0-511",
        },
    )
    for attempt in range(2):
        try:
            with urlopen(request, timeout=timeout) as response:
                body = response.read(512)
                status = getattr(response, "status", 200)
                content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                detected = detect_image_type(body)
                result.update({
                    "http_status": str(status),
                    "content_type": content_type,
                    "detected_image_type": detected or "",
                    "final_url": response.geturl(),
                })
                if 200 <= status < 300 and detected:
                    result["audit_status"] = "VALID"
                    result["note"] = "GET succeeded; image signature detected"
                elif 200 <= status < 300:
                    result["audit_status"] = "BROKEN"
                    result["note"] = "Response body did not contain a recognized image signature"
                else:
                    result["audit_status"] = "INCONCLUSIVE"
                    result["note"] = f"HTTP status {status}"
                return result
        except HTTPError as exc:
            result["http_status"] = str(exc.code)
            result["final_url"] = exc.geturl()
            if exc.code in (403, 408, 425, 429) or exc.code >= 500:
                result["audit_status"] = "INCONCLUSIVE"
                result["note"] = f"Server/access response: HTTP {exc.code}; retry may help"
                if attempt == 0 and exc.code in (429, 500, 502, 503, 504):
                    time.sleep(1.0)
                    continue
            else:
                result["note"] = f"HTTP {exc.code}"
            return result
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            result["audit_status"] = "INCONCLUSIVE"
            result["note"] = f"Network/URL error: {exc}"
            if attempt == 0:
                time.sleep(0.5)
                continue
            return result
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="product_images.csv", help="Input image mapping CSV")
    parser.add_argument("--output", default="product_image_audit.csv", help="Output audit report CSV")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent checks (default: 8)")
    parser.add_argument("--timeout", type=float, default=12, help="Per-request timeout in seconds")
    args = parser.parse_args()

    input_path = Path(args.input)
    with input_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if not reader.fieldnames or not {"product_id", "image_url"}.issubset(reader.fieldnames):
            raise SystemExit("Input CSV must contain product_id and image_url columns.")

    results: list[dict[str, str] | None] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(audit_one, row, args.timeout): index for index, row in enumerate(rows)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception as exc:  # Keep the audit complete even if one worker fails.
                row = rows[index]
                results[index] = {
                    "product_id": row.get("product_id", ""),
                    "product_name": row.get("product_name", ""),
                    "image_url": row.get("image_url", ""),
                    "match_status": row.get("match_status", ""),
                    "audit_status": "INCONCLUSIVE",
                    "http_status": "",
                    "content_type": "",
                    "detected_image_type": "",
                    "final_url": "",
                    "note": f"Unexpected audit error: {exc}",
                }

    fields = [
        "product_id", "product_name", "image_url", "match_status",
        "audit_status", "http_status", "content_type", "detected_image_type",
        "final_url", "note",
    ]
    with Path(args.output).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    counts = {status: sum(r["audit_status"] == status for r in results if r) for status in ("VALID", "BROKEN", "INCONCLUSIVE")}
    print(f"Rows checked: {len(rows)}")
    print(f"Valid images: {counts['VALID']}")
    print(f"Broken/non-image responses: {counts['BROKEN']}")
    print(f"Inconclusive/network-restricted: {counts['INCONCLUSIVE']}")
    print(f"Report written to: {args.output}")
    print("Only VALID rows have a successful GET plus a recognized image signature.")

if __name__ == "__main__":
    main()
