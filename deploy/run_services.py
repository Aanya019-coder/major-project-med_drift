"""Run the API privately and Streamlit publicly in one hosted container."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
stop_event = threading.Event()


def _request_stop(_signum: int, _frame: object) -> None:
    stop_event.set()


def _wait_for_api(api_process: subprocess.Popen[bytes], api_url: str) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if api_process.poll() is not None:
            raise RuntimeError(f"FastAPI exited during startup ({api_process.returncode}).")
        try:
            with urlopen(f"{api_url}/health", timeout=2) as response:
                if 200 <= response.status < 300:
                    return
        except (OSError, URLError):
            time.sleep(0.5)
    raise RuntimeError("FastAPI did not become healthy within 60 seconds.")


def _stop_processes(processes: list[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                # A process may exit between poll() and terminate().
                pass
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def main() -> int:
    api_port = int(os.getenv("MEDDRIFTGUARD_API_PORT", "8000"))
    public_port = int(os.getenv("PORT", "8501"))
    api_url = f"http://127.0.0.1:{api_port}"

    api_env = os.environ.copy()
    api_env.setdefault("MEDDRIFTGUARD_API_URL", api_url)
    processes: list[subprocess.Popen[bytes]] = []
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    try:
        api_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(api_port),
            ],
            cwd=ROOT,
            env=api_env,
        )
        processes.append(api_process)
        _wait_for_api(api_process, api_url)

        ui_env = os.environ.copy()
        ui_env.setdefault("MEDDRIFTGUARD_API_URL", api_url)
        ui_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "src/ui/streamlit_app.py",
                "--server.address",
                "0.0.0.0",
                "--server.port",
                str(public_port),
                "--server.headless",
                "true",
            ],
            cwd=ROOT,
            env=ui_env,
        )
        processes.append(ui_process)

        while not stop_event.wait(timeout=1):
            for process in processes:
                exit_code = process.poll()
                if exit_code is not None:
                    print(
                        f"A MedDriftGuard service exited unexpectedly ({exit_code}).",
                        file=sys.stderr,
                        flush=True,
                    )
                    return exit_code or 1
        return 0
    except Exception as error:
        print(f"Could not start MedDriftGuard: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        _stop_processes(processes)


if __name__ == "__main__":
    raise SystemExit(main())
