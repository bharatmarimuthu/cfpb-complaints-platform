"""Phase 8: the dashboard app. The loader's fallbacks, the bundled snapshot,
and every page rendering on the snapshot. Offline: no test downloads anything."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import requests

from cfpb_platform.dashboard import export as ex

APP_DIR = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(APP_DIR))
import data  # noqa: E402

SNAPSHOT_BYTES = data.SNAPSHOT.read_bytes()


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, timeout):
        self.calls += 1
        r = self.responses[min(self.calls, len(self.responses)) - 1]
        if isinstance(r, Exception):
            raise r
        status, body = r
        return type("R", (), {"status_code": status, "content": body})()


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(data, "RETRY_WAITS_S", (0.0, 0.0))
    monkeypatch.delenv("DASHBOARD_DATA", raising=False)


def rezip(mutate) -> bytes:
    src = zipfile.ZipFile(io.BytesIO(SNAPSHOT_BYTES))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in src.namelist():
            z.writestr(name, mutate(name, src.read(name)))
    return out.getvalue()


def test_app_and_pipeline_agree_on_the_schema():
    assert data.SCHEMA_VERSION == ex.SCHEMA_VERSION
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(SNAPSHOT_BYTES)).read("manifest.json"))
    assert manifest["sample"] is True
    assert {t: list(v["columns"].items()) for t, v in manifest["tables"].items()} == \
        {t: [tuple(c) for c in cols] for t, cols in ex.SCHEMAS.items()}


def test_live_bundle_is_used_when_the_download_works():
    s = FakeSession((200, SNAPSHOT_BYTES))
    b = data.load("https://example.test/dashboard.zip", session=s)
    assert b.source == "live" and b.reason is None and set(b.tables) == set(ex.SCHEMAS)


def test_a_transient_error_is_retried():
    s = FakeSession(requests.ConnectionError(), (502, b""), (200, SNAPSHOT_BYTES))
    assert data.load("u", session=s).source == "live" and s.calls == 3


@pytest.mark.parametrize("responses, reason", [
    ((requests.Timeout(),), "download failed (Timeout)"),
    (((404, b"Not Found"),), "download failed (HTTP 404)"),
    (((200, b"<html>not a zip</html>"),), "unreadable bundle"),
])
def test_falls_back_to_the_snapshot(responses, reason):
    b = data.load("u", session=FakeSession(*responses))
    assert b.source == "snapshot" and reason in b.reason
    assert b.manifest["sample"] is True and len(b["anomaly_flags"]) > 0


def test_schema_mismatch_falls_back():
    def bump(name, body):
        if name != "manifest.json":
            return body
        m = json.loads(body)
        m["schema_version"] = data.SCHEMA_VERSION + 1
        return json.dumps(m)
    b = data.load("u", session=FakeSession((200, rezip(bump))))
    assert b.source == "snapshot" and "data format" in b.reason


def test_row_count_mismatch_is_rejected():
    def lie(name, body):
        if name != "manifest.json":
            return body
        m = json.loads(body)
        m["tables"]["anomaly_flags"]["rows"] += 1
        return json.dumps(m)
    with pytest.raises(data.BundleError, match="anomaly_flags"):
        data.read_bundle(rezip(lie))


def test_forced_snapshot(monkeypatch):
    monkeypatch.setenv("DASHBOARD_DATA", "snapshot")
    b = data.load("u", session=FakeSession(AssertionError("must not download")))
    assert b.source == "snapshot"


# ---------- every page renders on the snapshot ----------

PAGES = ["overview", "health", "trends", "anomalies", "evaluation", "classifier"]


def run_page(page: str, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DASHBOARD_DATA", "snapshot")
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60)
    at.run()
    if page != "overview":
        at.switch_page(f"views/{page}.py").run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_on_the_snapshot(page, monkeypatch):
    at = run_page(page, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.title) == 1
    captions = " ".join(c.value for c in at.caption)
    assert "Data as of" in captions
    # The sample is always labelled as such.
    assert any("bundled sample" in w.value for w in at.warning)


def test_anomaly_series_outside_the_sample_says_so(monkeypatch):
    at = run_page("anomalies", monkeypatch)
    snap = data.load()
    have = set(snap["anomaly_series"].series_id)
    missing = sorted(set(snap["anomaly_flags"].series_id) - have)
    if not missing:
        pytest.skip("every flagged series is in the sample")
    at.selectbox(key="series_pick").set_value(missing[0]).run()
    assert not at.exception
    assert any("isn't in the sample" in i.value for i in at.info)
