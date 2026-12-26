#!/usr/bin/env python3
"""Build the static SimReady asset catalog (simready.json) from HuggingFace.

Queries the pinned nvidia/simready-assets repository tree API recursively using
Link rel="next" pagination, handles HTTP 429 RateLimit / Retry-After headers
and transient network/5xx errors, groups files by top-level package directory,
and writes deterministic JSON metadata for RayTrophi Studio.

Stdlib only (no external pip dependencies).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.client
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO = "nvidia/simready-assets"
DEFAULT_REVISION = "c87614185fef57102b9c9dc1d44b5fa7a2a5d844"
DEFAULT_LIMIT = 1000
DEFAULT_PROGRESS_INTERVAL = 25
USER_AGENT = "RayTrophiStudio-SimReadyCatalogBuilder/1.0"

# Single singular/plural merge table for raw package category prefixes.
CATEGORY_ALIASES: dict[str, str] = {
    "appliances": "appliance",
    "bags": "bag",
    "barrels": "barrel",
    "baskets": "basket",
    "bins": "bin",
    "bottles": "bottle",
    "boxes": "box",
    "brackets": "bracket",
    "buckets": "bucket",
    "cabinets": "cabinet",
    "cables": "cable",
    "cans": "can",
    "carts": "cart",
    "chairs": "chair",
    "cones": "cone",
    "containers": "container",
    "crates": "crate",
    "cups": "cup",
    "dishes": "dish",
    "doors": "door",
    "drawers": "drawer",
    "drums": "drum",
    "electronics": "electronic",
    "equipments": "equipment",
    "fittings": "fitting",
    "fixtures": "fixture",
    "folders": "folder",
    "foods": "food",
    "fruits": "fruit",
    "glasses": "glass",
    "gloves": "glove",
    "handles": "handle",
    "helmets": "helmet",
    "instruments": "instrument",
    "jars": "jar",
    "keys": "key",
    "ladders": "ladder",
    "lamps": "lamp",
    "lights": "light",
    "machines": "machine",
    "magazines": "magazine",
    "markers": "marker",
    "materials": "material",
    "monitors": "monitor",
    "packages": "package",
    "pallets": "pallet",
    "panels": "panel",
    "parts": "part",
    "pipes": "pipe",
    "plants": "plant",
    "plates": "plate",
    "primitives": "primitive",
    "props": "prop",
    "racks": "rack",
    "shelve": "shelf",
    "shelves": "shelf",
    "signs": "sign",
    "tables": "table",
    "tanks": "tank",
    "tools": "tool",
    "totes": "tote",
    "toys": "toy",
    "trays": "tray",
    "tubes": "tube",
    "utensils": "utensil",
    "vegetables": "vegetable",
    "vehicles": "vehicle",
    "walls": "wall",
    "wires": "wire",
}

_DIMENSION_RE = re.compile(
    r"^(?:"
    r"[hwld]?\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)*"
    r"(?:mm|cm|m|km|in|ft|yd|kg|g|lb|oz|l|ml|gal|w|kw|v|kv|a|hz|mhz|ghz|deg)"
    r"|[hwld]\d+(?:x\d+)*"
    r"|\d+x\d+(?:x\d+)?"
    r")$",
    re.IGNORECASE,
)
_SHORT_NUM_TAG_RE = re.compile(r"^\d+[dk]$", re.IGNORECASE)
_VARIANT_CODE_RE = re.compile(r"^[a-z]\d+$", re.IGNORECASE)
_LINK_ENTRY_RE = re.compile(r"<([^>]+)>\s*;\s*([^,]+)")
_REL_NEXT_RE = re.compile(r'(?:^|;)\s*rel\s*=\s*"?next"?(?:\s*;|$)', re.IGNORECASE)
_RATELIMIT_T_RE = re.compile(r"\bt=(\d+)")


def default_output_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "RayTrophiStudio" / "assets" / "asset_library" / "simready.json"


def _parse_next_link(headers: http.client.HTTPMessage, current_url: str) -> str | None:
    link_values = headers.get_all("Link") or []
    for raw_header in link_values:
        for url_part, params_part in _LINK_ENTRY_RE.findall(raw_header):
            if _REL_NEXT_RE.search(params_part):
                return urllib.parse.urljoin(current_url, url_part.strip())
    return None


def _parse_rate_limit_wait(headers: http.client.HTTPMessage, attempt: int) -> float:
    rate_limit = headers.get("RateLimit", "")
    match = _RATELIMIT_T_RE.search(rate_limit)
    if match:
        return float(int(match.group(1)) + 1)

    retry_after = headers.get("Retry-After", "").strip()
    if retry_after:
        try:
            return float(int(float(retry_after)) + 1)
        except ValueError:
            pass

    return float(min(60, 2 ** min(attempt, 6)))


def fetch_json_page(
    url: str,
    timeout: float = 60.0,
    max_retries: int = 12,
) -> tuple[list[dict], str | None]:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                data = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(data, list):
                    raise ValueError(f"Expected JSON list from {url}, got {type(data).__name__}")
                next_url = _parse_next_link(resp.headers, url)
                return data, next_url
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 429:
                wait_s = _parse_rate_limit_wait(exc.headers, attempt)
                print(
                    f"[rate-limit] HTTP 429 on attempt {attempt + 1}; sleeping {wait_s:.0f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            if 500 <= exc.code < 600:
                wait_s = float(min(60, 2 ** min(attempt, 6)))
                print(
                    f"[retry] HTTP {exc.code} on attempt {attempt + 1}; sleeping {wait_s:.0f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            raise
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            wait_s = float(min(60, 2 ** min(attempt, 6)))
            print(
                f"[retry] {type(exc).__name__}: {exc} (attempt {attempt + 1}); "
                f"sleeping {wait_s:.0f}s...",
                flush=True,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts: {last_error}")


def derive_title(pkg_id: str) -> str:
    tokens = [tok for tok in pkg_id.split("_") if tok]
    formatted: list[str] = []
    for tok in tokens:
        if tok.isupper() and tok.isalpha():
            formatted.append(tok)
        elif _DIMENSION_RE.match(tok):
            formatted.append(tok.lower())
        elif _SHORT_NUM_TAG_RE.match(tok):
            formatted.append(tok.upper())
        elif _VARIANT_CODE_RE.match(tok):
            formatted.append(tok.upper())
        elif any(ch.isupper() for ch in tok):
            # Preserve internal uppercase letters in acronyms/compounds (e.g. HVgenerator, Xray).
            formatted.append(tok[0].upper() + tok[1:])
        else:
            formatted.append(tok.capitalize())
    return " ".join(formatted)


def normalize_category(pkg_id: str) -> str:
    prefix = pkg_id.split("_", 1)[0].lower()
    return CATEGORY_ALIASES.get(prefix, prefix)


def _select_root_usd(root_candidates: list[str]) -> str | None:
    if not root_candidates:
        return None
    # Deterministic ASCII sort; prefer .usd before .usda only if multiple exist.
    ordered = sorted(root_candidates)
    return ordered[0]


def _select_thumb(thumb_candidates: list[str], root_usd: str | None) -> str | None:
    if not thumb_candidates:
        return None
    ordered = sorted(thumb_candidates)
    if root_usd:
        root_stem = Path(root_usd).stem.lower()
        expected_name = f"{root_stem}_thumbnail.png"
        for cand in ordered:
            if Path(cand).name.lower() == expected_name:
                return cand
    return ordered[0]


def build_catalog(
    repo: str,
    revision: str,
    limit: int = DEFAULT_LIMIT,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
) -> tuple[dict, dict]:
    start_time = time.monotonic()
    url: str | None = (
        f"https://huggingface.co/api/datasets/{repo}/tree/{revision}"
        f"?recursive=true&limit={limit}"
    )

    # pkg_id -> accumulator
    packages_raw: dict[str, dict] = {}
    pages_fetched = 0
    total_entries = 0
    total_files = 0
    root_level_files_ignored = 0

    while url is not None:
        entries, next_url = fetch_json_page(url)
        pages_fetched += 1
        total_entries += len(entries)

        for entry in entries:
            if entry.get("type") != "file":
                continue
            path = entry.get("path", "")
            if "/" not in path:
                root_level_files_ignored += 1
                continue

            total_files += 1
            pkg_id, rel_path = path.split("/", 1)
            acc = packages_raw.get(pkg_id)
            if acc is None:
                acc = {
                    "root_candidates": [],
                    "thumb_candidates": [],
                    "bytes": 0,
                }
                packages_raw[pkg_id] = acc

            rel_lower = rel_path.lower()

            # Root USD: direct child of simready_usd/ ending in .usd or .usda.
            if rel_lower.startswith("simready_usd/"):
                sub = rel_path[len("simready_usd/"):]
                if "/" not in sub:
                    sub_lower = sub.lower()
                    if sub_lower.endswith(".usd") or sub_lower.endswith(".usda"):
                        acc["root_candidates"].append(rel_path)

            # Thumbnail: simready_usd/.thumbs/*_thumbnail.png
            if rel_lower.startswith("simready_usd/.thumbs/"):
                sub_thumb = rel_path[len("simready_usd/.thumbs/"):]
                if "/" not in sub_thumb and sub_thumb.lower().endswith("_thumbnail.png"):
                    acc["thumb_candidates"].append(rel_path)

            # Downloadable bytes: exclude /.thumbs/ and /source_assets/.
            slash_rel = "/" + rel_lower
            if "/.thumbs/" not in slash_rel and "/source_assets/" not in slash_rel:
                raw_size = entry.get("size")
                if raw_size is None:
                    lfs_info = entry.get("lfs")
                    if isinstance(lfs_info, dict):
                        raw_size = lfs_info.get("size")
                if isinstance(raw_size, int) and raw_size > 0:
                    acc["bytes"] += raw_size

        if pages_fetched == 1 or (
            progress_interval > 0 and pages_fetched % progress_interval == 0
        ):
            elapsed = time.monotonic() - start_time
            print(
                f"[page {pages_fetched:4d}] {total_entries:7d} entries, "
                f"{total_files:7d} files, {len(packages_raw):5d} packages ({elapsed:.1f}s)",
                flush=True,
            )

        url = next_url

    packages: list[dict] = []
    zero_root_ids: list[str] = []
    multi_root_ids: list[tuple[str, list[str]]] = []
    multi_thumb_ids: list[tuple[str, list[str]]] = []
    raw_prefixes: set[str] = set()
    categories: set[str] = set()

    for pkg_id in sorted(packages_raw.keys()):
        acc = packages_raw[pkg_id]
        root_candidates = sorted(acc["root_candidates"])
        thumb_candidates = sorted(acc["thumb_candidates"])

        if len(root_candidates) == 0:
            zero_root_ids.append(pkg_id)
        elif len(root_candidates) > 1:
            multi_root_ids.append((pkg_id, root_candidates))

        if len(thumb_candidates) > 1:
            multi_thumb_ids.append((pkg_id, thumb_candidates))

        raw_prefixes.add(pkg_id.split("_", 1)[0].lower())
        category = normalize_category(pkg_id)
        categories.add(category)

        selected_root = _select_root_usd(root_candidates)
        packages.append(
            {
                "id": pkg_id,
                "title": derive_title(pkg_id),
                "category": category,
                "root": selected_root,
                "thumb": _select_thumb(thumb_candidates, selected_root),
                "bytes": acc["bytes"],
            }
        )

    thumb_count = sum(1 for pkg in packages if pkg["thumb"] is not None)
    root_present_count = sum(1 for pkg in packages if pkg["root"] is not None)
    total_bytes = sum(pkg["bytes"] for pkg in packages)

    catalog = {
        "repo": repo,
        "revision": revision,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "license": "CC-BY-4.0",
        "root_relative_to": "package",
        "package_count": len(packages),
        "thumb_count": thumb_count,
        "packages": packages,
    }

    stats = {
        "pages_fetched": pages_fetched,
        "total_entries": total_entries,
        "total_files": total_files,
        "root_level_files_ignored": root_level_files_ignored,
        "package_count": len(packages),
        "root_present_count": root_present_count,
        "root_missing_count": len(packages) - root_present_count,
        "thumb_present_count": thumb_count,
        "thumb_missing_count": len(packages) - thumb_count,
        "total_bytes": total_bytes,
        "total_gb": total_bytes / (1024 ** 3),
        "total_gb_decimal": total_bytes / 1_000_000_000.0,
        "raw_prefix_count": len(raw_prefixes),
        "category_count": len(categories),
        "raw_prefixes": sorted(raw_prefixes),
        "categories": sorted(categories),
        "zero_root_ids": zero_root_ids,
        "multi_root_ids": multi_root_ids,
        "multi_thumb_ids": multi_thumb_ids,
        "elapsed_seconds": time.monotonic() - start_time,
    }
    return catalog, stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SimReady asset catalog JSON from HuggingFace tree API."
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"HuggingFace dataset repo (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help=f"Pinned git commit/revision (default: {DEFAULT_REVISION})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output_path(),
        help="Output JSON file path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Tree API page limit (default: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=DEFAULT_PROGRESS_INTERVAL,
        help=f"Print progress every N pages (default: {DEFAULT_PROGRESS_INTERVAL})",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Write compact JSON without indentation",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"Building SimReady catalog for {args.repo}@{args.revision}...", flush=True)

    catalog, stats = build_catalog(
        repo=args.repo,
        revision=args.revision,
        limit=args.limit,
        progress_interval=args.progress_interval,
    )

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        if args.compact:
            json.dump(catalog, fh, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(catalog, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    tmp_path.replace(output_path)

    file_size = output_path.stat().st_size
    print(
        f"\nDone in {stats['elapsed_seconds']:.1f}s -> {output_path} ({file_size:,} bytes)",
        flush=True,
    )
    print(
        f"Pages: {stats['pages_fetched']}, entries: {stats['total_entries']:,}, "
        f"files: {stats['total_files']:,} (root ignored: {stats['root_level_files_ignored']})",
        flush=True,
    )
    print(
        f"Packages: {stats['package_count']:,}, "
        f"root present: {stats['root_present_count']:,} / missing: {stats['root_missing_count']}, "
        f"thumbs present: {stats['thumb_present_count']:,} / missing: {stats['thumb_missing_count']:,}",
        flush=True,
    )
    print(
        f"Total downloadable: {stats['total_bytes']:,} bytes "
        f"({stats['total_gb']:.2f} GiB / {stats['total_gb_decimal']:.2f} GB)",
        flush=True,
    )
    print(
        f"Categories: {stats['category_count']} unique "
        f"(merged from {stats['raw_prefix_count']} raw prefixes)",
        flush=True,
    )

    if stats["zero_root_ids"]:
        print(
            f"[anomaly] {len(stats['zero_root_ids'])} packages with 0 root USDs: "
            f"{stats['zero_root_ids'][:10]}",
            flush=True,
        )
    if stats["multi_root_ids"]:
        print(
            f"[anomaly] {len(stats['multi_root_ids'])} packages with >1 root USDs: "
            f"{stats['multi_root_ids'][:10]}",
            flush=True,
        )
    if stats["multi_thumb_ids"]:
        print(
            f"[anomaly] {len(stats['multi_thumb_ids'])} packages with >1 thumbnails: "
            f"{stats['multi_thumb_ids'][:10]}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
