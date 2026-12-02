"""Phase 8: publishing the dashboard bundle to a GitHub Release.

Publishing must never fail daily_refresh: it retries, then gives up with a
WARN check. No test talks to GitHub; a fake publisher or a fake gh script
stands in."""
from __future__ import annotations

import json
import os
import stat

import dagster as dg
import duckdb
import pytest

from cfpb_platform.dashboard import export as ex
from cfpb_platform.orchestration.dashboard_assets import (
    PublishError,
    ReleasePublisher,
    dashboard_publish,
)


@pytest.fixture
def bundle(tmp_path):
    ex.export(duckdb.connect(), tmp_path)
    return tmp_path


class FakePublisher(ReleasePublisher):
    failures: int = 0          # fail this many times, then succeed
    wrong_size: bool = False

    def upload(self, files):
        calls = int(os.environ.get("_FAKE_CALLS", "0")) + 1
        os.environ["_FAKE_CALLS"] = str(calls)
        if calls <= self.failures:
            raise PublishError("HTTP 502 from uploads.github.com")
        return {f.name: f.stat().st_size + (1 if self.wrong_size else 0) for f in files}


@pytest.fixture(autouse=True)
def _reset_calls(monkeypatch):
    monkeypatch.setenv("_FAKE_CALLS", "0")


def publish(bundle, **fake):
    result = dg.materialize(
        [dashboard_publish],
        resources={"dashboard_publisher": FakePublisher(**fake)},
        run_config={"ops": {"dashboard__publish": {"config": {
            "out_dir": str(bundle), "retry_delays_s": [0.0, 0.0, 0.0]}}}},
        raise_on_error=False,
    )
    assert result.success                       # never fails the run
    [check] = result.get_asset_check_evaluations()
    assert check.check_name == "dashboard_published"
    assert check.severity == dg.AssetCheckSeverity.WARN
    meta = {k: v.value for k, v in result.asset_materializations_for_node(
        "dashboard__publish")[0].metadata.items()}
    return check, meta


def test_publish_success(bundle):
    check, meta = publish(bundle)
    assert check.passed and meta["published"] and meta["attempts"] == 1


def test_publish_retries_then_succeeds(bundle):
    check, meta = publish(bundle, failures=2)
    assert check.passed and meta["attempts"] == 3


def test_publish_gives_up_with_a_warning_not_a_failure(bundle):
    check, meta = publish(bundle, failures=99)
    assert not check.passed and not meta["published"] and meta["attempts"] == 4
    assert "502" in meta["error"]


def test_publish_size_mismatch_counts_as_failure(bundle):
    check, meta = publish(bundle, wrong_size=True)
    assert not check.passed and "don't match" in meta["error"]


def test_publish_without_a_bundle_warns(tmp_path):
    check, meta = publish(tmp_path)
    assert not check.passed and "nothing to publish" in meta["error"]


# ---------- the real resource, against a fake gh ----------

FAKE_GH = """#!/bin/sh
echo "$@" >> "{log}"
case "$1 $2" in
  "release view")
    if [ ! -f "{state}" ]; then echo "release not found" >&2; exit 1; fi
    case "$*" in *assets*) cat "{state}";; *) echo '{{"tagName":"dashboard-data"}}';; esac ;;
  "release create") echo '{{"assets": []}}' > "{state}" ;;
  "release upload")
    shift 3
    out='{{"assets": ['; sep=''
    for f in "$@"; do
      case "$f" in --*) break;; esac
      out="$out$sep{{\\"name\\": \\"$(basename "$f")\\", \\"size\\": $(wc -c < "$f" | tr -d ' ')}}"; sep=','
    done
    echo "$out]}}" > "{state}" ;;
esac
"""


def test_release_publisher_creates_the_release_then_clobbers(bundle, tmp_path):
    log, state = tmp_path / "gh.log", tmp_path / "release.json"
    gh = tmp_path / "gh"
    gh.write_text(FAKE_GH.format(log=log, state=state))
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)

    files = [bundle / "current" / ex.BUNDLE_NAME, bundle / "current" / ex.MANIFEST_NAME]
    pub = ReleasePublisher(gh_bin=str(gh), repo="owner/name")
    sizes = pub.upload(files)
    assert sizes == {f.name: f.stat().st_size for f in files}
    calls = log.read_text().splitlines()
    assert calls[0].startswith("release view dashboard-data")
    assert calls[1].startswith("release create dashboard-data") and "--prerelease" in calls[1]
    assert "--clobber" in calls[2] and calls[2].endswith("--repo owner/name")

    log.write_text("")
    pub.upload(files)                              # release exists now: no create
    assert not any(c.startswith("release create") for c in log.read_text().splitlines())


def test_release_publisher_without_gh(monkeypatch):
    monkeypatch.setattr("cfpb_platform.orchestration.dashboard_assets.GH_CANDIDATES", ())
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.delenv("GH_BIN", raising=False)
    with pytest.raises(PublishError, match="not found"):
        ReleasePublisher().upload([])
