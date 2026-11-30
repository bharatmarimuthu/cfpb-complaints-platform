"""Dagster resources: the things assets need from the outside world.

Wrapping the warehouse and the API client as resources means tests can swap
in a temporary DuckDB file and a fake API without touching asset code.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Iterator

import duckdb
from dagster import ConfigurableResource

from .. import warehouse
from ..client import CFPBClient
from ..config import Settings

# src/cfpb_platform/orchestration/resources.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[3]
DBT_PROJECT_DIR = REPO_ROOT / "transform"


def resolve_db_path(path: str | None = None) -> str:
    """Absolute path to the warehouse file.

    The ingestion job resolves CFPB_DB_PATH relative to the current directory,
    while dbt's profile resolves it relative to transform/. Under Dagster both
    run in one process tree, so we pin a single absolute path and hand it to
    both (dbt reads it from the environment).
    """
    raw = path or os.getenv("CFPB_DB_PATH") or Settings().db_path
    p = Path(raw)
    return str(p if p.is_absolute() else (REPO_ROOT / p).resolve())


def dbt_executable() -> str:
    """The `dbt` installed alongside this Python, so it works even if the env isn't activated."""
    candidate = Path(sys.executable).parent / "dbt"
    return str(candidate) if candidate.exists() else "dbt"


class WarehouseLocked(RuntimeError):
    """Another process kept the warehouse file locked for longer than we wait."""


class DuckDBWarehouse(ConfigurableResource):
    """The DuckDB warehouse file shared by ingestion and dbt.

    DuckDB allows one writer process at a time, so two runs that touch the file
    at once (say the 03:00 `daily_refresh` and a hand-launched narratives run)
    collide. Opening a connection waits up to `lock_wait_s` for the other
    process to let go, retrying with backoff, before giving up.
    """

    db_path: str
    lock_wait_s: float = 300.0

    def _connect(self) -> duckdb.DuckDBPyConnection:
        deadline = time.monotonic() + self.lock_wait_s
        delay = 0.5
        while True:
            try:
                return warehouse.connect(self.db_path)
            except duckdb.IOException as e:
                if "lock" not in str(e).lower():
                    raise
                if time.monotonic() + delay > deadline:
                    raise WarehouseLocked(
                        f"{self.db_path} was still locked by another process after "
                        f"{self.lock_wait_s:.0f}s (often a daily_refresh run). "
                        f"Rerun once it finishes. DuckDB said: {e}"
                    ) from e
                time.sleep(delay)
                delay = min(delay * 2, 15.0)

    @contextmanager
    def get_connection(self) -> Iterator[duckdb.DuckDBPyConnection]:
        # Closing the connection as soon as ingestion finishes lets the dbt
        # subprocess open the file.
        con = self._connect()
        try:
            yield con
        finally:
            con.close()


class CFPBApi(ConfigurableResource):
    """Builds the CFPB API client. Tests override get_client with a fake."""

    def get_settings(self, db_path: str) -> Settings:
        return replace(Settings.from_env(), db_path=db_path)

    def get_client(self, settings: Settings) -> CFPBClient:
        return CFPBClient(settings)


def _parent_and_command(pid: int) -> tuple[int, str] | None:
    out = subprocess.run(["ps", "-o", "ppid=,command=", "-p", str(pid)],
                         capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    ppid, _, command = out.partition(" ")
    return int(ppid), command


def run_worker_pid() -> int:
    """PID of the process that owns the whole Dagster run.

    Each step runs in its own child process, and the ingest step's retries
    wait between attempts with no step process alive at all. The run worker
    (`dagster api execute_run`) lives from the first step to the last, so it's
    the process to stay awake for. Under the daemon it's the process the code
    server (`dagster api grpc`) started; launched as a subprocess it's
    `dagster api execute_run`. Falls back to this process, which is the run
    itself when the job runs in-process (`dagster asset materialize`, tests).
    """
    pid = os.getpid()
    while pid > 1:
        info = _parent_and_command(pid)
        if info is None:
            break
        ppid, command = info
        if "execute_run" in command:
            return pid
        parent = _parent_and_command(ppid)
        if parent is not None and "api grpc" in parent[1]:
            return pid
        pid = ppid
    return os.getpid()


class KeepAwake(ConfigurableResource):
    """Stops the Mac from idle-sleeping until the run finishes.

    The 03:00 refresh runs while nobody is using the machine. A scheduled
    wake doesn't hold the Mac awake, so it can fall back asleep partway
    through a 7-minute run. `caffeinate -i -w <pid>` blocks idle sleep until
    that process exits and then quits by itself, so the Mac sleeps normally
    once the run is done (or fails). Does nothing where `caffeinate` doesn't
    exist (Linux CI).
    """

    enabled: bool = True

    def hold_until_run_ends(self, log=None) -> int | None:
        """Start caffeinate for the run worker. Returns caffeinate's PID, or None."""
        if not self.enabled or sys.platform != "darwin" or shutil.which("caffeinate") is None:
            return None
        target = run_worker_pid()
        proc = subprocess.Popen(["caffeinate", "-i", "-w", str(target)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        if log is not None:
            log.info(f"Keeping the Mac awake until process {target} exits (caffeinate pid {proc.pid}).")
        return proc.pid
