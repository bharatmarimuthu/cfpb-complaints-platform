"""Load the dashboard's data: the latest GitHub Release bundle, or the bundled sample.

The app never touches the warehouse. Once a day the pipeline uploads
dashboard.zip (Parquet tables + manifest.json) to the `dashboard-data`
release. This module downloads it (cached for an hour), checks the schema
version, and falls back to a small sample shipped with the app if anything
goes wrong, saying why.

DASHBOARD_DATA=snapshot forces the sample (tests, offline work),
DASHBOARD_DATA=<path> reads a local dashboard.zip, and DASHBOARD_DATA_URL
points at another published bundle.
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# Must match cfpb_platform.dashboard.export.SCHEMA_VERSION.
SCHEMA_VERSION = 1
REPO = "bharatmarimuthu/cfpb-complaints-platform"
RELEASE_URL = f"https://github.com/{REPO}/releases/download/dashboard-data/dashboard.zip"
SNAPSHOT = Path(__file__).parent / "snapshot" / "dashboard.zip"
TIMEOUT_S = 10
RETRY_WAITS_S = (1.0, 3.0)        # waits between the 3 tries
STALE_AFTER_H = 48


@dataclass
class Bundle:
    tables: dict[str, pd.DataFrame]
    manifest: dict
    source: str                     # "live" | "snapshot"
    reason: str | None = None       # why the snapshot is shown
    loaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    @property
    def as_of(self) -> datetime | None:
        v = self.manifest.get("as_of")
        return datetime.fromisoformat(v) if v else None

    @property
    def stale_hours(self) -> float | None:
        if self.source != "live" or not self.as_of:
            return None
        h = (datetime.now(timezone.utc) - self.as_of).total_seconds() / 3600
        return h if h > STALE_AFTER_H else None


class BundleError(RuntimeError):
    pass


def read_bundle(raw: bytes) -> tuple[dict[str, pd.DataFrame], dict]:
    """Parse a dashboard.zip. Raises BundleError if it isn't one we can use."""
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
        manifest = json.loads(z.read("manifest.json"))
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        raise BundleError(f"unreadable bundle ({type(e).__name__})") from e
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise BundleError(f"data format {manifest.get('schema_version')} "
                          f"but the app expects {SCHEMA_VERSION}")
    tables = {}
    for name, info in manifest["tables"].items():
        try:
            df = pd.read_parquet(io.BytesIO(z.read(f"{name}.parquet")))
        except Exception as e:  # noqa: BLE001 - any parse error means a bad bundle
            raise BundleError(f"table {name} unreadable ({type(e).__name__})") from e
        if len(df) != info["rows"]:
            raise BundleError(f"table {name} has {len(df)} rows, manifest says {info['rows']}")
        for col, typ in info.get("columns", {}).items():
            if typ == "DATE" and col in df:     # parquet dates arrive as datetime.date objects
                df[col] = pd.to_datetime(df[col])
        tables[name] = df
    return tables, manifest


def download(url: str, session=None) -> bytes:
    s = session or requests
    last = None
    for wait in (0.0, *RETRY_WAITS_S):
        if wait:
            time.sleep(wait)
        try:
            r = s.get(url, timeout=TIMEOUT_S)
            if r.status_code == 200:
                return r.content
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = type(e).__name__
    raise BundleError(f"download failed ({last})")


def load(url: str | None = None, session=None) -> Bundle:
    """The live bundle, or the sample with the reason it's being shown."""
    reason = None
    forced = os.getenv("DASHBOARD_DATA")
    if forced == "snapshot":
        reason = "DASHBOARD_DATA=snapshot"
    elif forced:    # a local dashboard.zip, e.g. data/dashboard/current/dashboard.zip
        tables, manifest = read_bundle(Path(forced).read_bytes())
        return Bundle(tables, manifest, "live")
    else:
        try:
            tables, manifest = read_bundle(
                download(url or os.getenv("DASHBOARD_DATA_URL") or RELEASE_URL, session))
            return Bundle(tables, manifest, "live")
        except BundleError as e:
            reason = str(e)
    tables, manifest = read_bundle(SNAPSHOT.read_bytes())
    return Bundle(tables, manifest, "snapshot", reason)
