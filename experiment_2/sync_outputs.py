from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from experiment_2.config import DEFAULT_OUTPUT_DIR


OUTPUT_VOLUME_NAME = "nih-training-outputs"
REMOTE_EXPERIMENT_ROOT = "/experiment_2"
DEFAULT_SYNC_INTERVAL_SECONDS = 30.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sync experiment_2 outputs from the Modal volume to the local workspace.")
    parser.add_argument("--run-name", required=True, type=str)
    parser.add_argument("--destination", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--interval-seconds", type=float, default=DEFAULT_SYNC_INTERVAL_SECONDS)
    parser.add_argument("--once", action="store_true")
    return parser


def _volume_command(*args: str) -> list[str]:
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("Could not find 'uv' on PATH for Modal volume sync")
    return [uv_bin, "run", "modal", *args]


def _remote_run_dir(run_name: str) -> str:
    return f"{REMOTE_EXPERIMENT_ROOT}/{run_name}"


def _local_run_dir(destination: Path, run_name: str) -> Path:
    return destination / run_name


def _remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
        return
    path.unlink()


def sync_run_outputs(run_name: str, destination: Path = DEFAULT_OUTPUT_DIR) -> bool:
    remote_run_dir = _remote_run_dir(run_name)
    local_run_dir = _local_run_dir(destination, run_name)
    local_run_dir.parent.mkdir(parents=True, exist_ok=True)

    ls_result = subprocess.run(
        _volume_command("volume", "ls", OUTPUT_VOLUME_NAME, remote_run_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if ls_result.returncode != 0:
        stderr = ls_result.stderr.strip()
        stdout = ls_result.stdout.strip()
        message = stderr or stdout
        if "does not exist" in message.lower() or "not found" in message.lower() or "no such file" in message.lower():
            return False
        raise RuntimeError(f"Failed to inspect remote run directory {remote_run_dir}: {message}")

    with tempfile.TemporaryDirectory(dir=local_run_dir.parent) as tmp_dir:
        staged_root = Path(tmp_dir)
        get_result = subprocess.run(
            _volume_command("volume", "get", "--force", OUTPUT_VOLUME_NAME, remote_run_dir, str(staged_root)),
            capture_output=True,
            text=True,
            check=False,
        )
        if get_result.returncode != 0:
            stderr = get_result.stderr.strip()
            stdout = get_result.stdout.strip()
            raise RuntimeError(f"Failed to sync remote run directory {remote_run_dir}: {stderr or stdout}")

        staged_run_dir = staged_root / run_name
        if not staged_run_dir.exists():
            raise RuntimeError(f"Modal sync did not materialize expected local directory {staged_run_dir}")

        backup_run_dir = local_run_dir.parent / f".{local_run_dir.name}.previous"
        _remove_path(backup_run_dir)
        if local_run_dir.exists():
            local_run_dir.replace(backup_run_dir)
        staged_run_dir.replace(local_run_dir)
        _remove_path(backup_run_dir)

    print(
        json.dumps(
            {
                "event": "local_sync_complete",
                "run_name": run_name,
                "remote_run_dir": remote_run_dir,
                "local_run_dir": str(local_run_dir),
            },
            sort_keys=True,
        )
    )
    return True


def poll_run_outputs(
    run_name: str,
    destination: Path = DEFAULT_OUTPUT_DIR,
    interval_seconds: float = DEFAULT_SYNC_INTERVAL_SECONDS,
    stop_event: threading.Event | None = None,
) -> None:
    while True:
        if stop_event is not None and stop_event.is_set():
            return

        try:
            synced = sync_run_outputs(run_name=run_name, destination=destination)
        except Exception as exc:
            print(json.dumps({"event": "local_sync_error", "run_name": run_name, "error": str(exc)}, sort_keys=True))
            synced = False

        if stop_event is None:
            return

        if synced:
            print(json.dumps({"event": "local_sync_wait", "interval_seconds": interval_seconds, "run_name": run_name}, sort_keys=True))

        if stop_event.wait(interval_seconds):
            return


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.once:
        sync_run_outputs(run_name=args.run_name, destination=args.destination)
        return
    poll_run_outputs(run_name=args.run_name, destination=args.destination, interval_seconds=args.interval_seconds, stop_event=threading.Event())


if __name__ == "__main__":
    main()
