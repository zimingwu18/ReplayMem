"""Run the complete ALFWorld experiment in the background on Windows."""
import ctypes
from datetime import datetime
import json
import msvcrt
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

PROJECT = Path(__file__).resolve().parents[2]
BUILD = PROJECT / ".build" / "alfworld"
WSL_PROJECT = "/mnt/d/files/homework/sjwj-qm"
WSL = ["wsl.exe", "-d", "Ubuntu-22.04", "--cd", WSL_PROJECT, "--"]
LOG_ROOT = BUILD / "overnight"
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x1
EXPECTED_MODELS = {
    8001: "Qwen/Qwen3-4B-Instruct-2507",
    8002: "Qwen/Qwen3-Embedding-0.6B",
}


def status(state, logs, detail=""):
    data = {"state": state, "logs": str(logs), "detail": detail,
            "updated": datetime.now().isoformat(timespec="seconds")}
    temp = LOG_ROOT / "latest.tmp"
    temp.write_text(json.dumps(data, indent=2), encoding="utf8")
    temp.replace(LOG_ROOT / "latest.json")


def launch(args, logfile, env=None, append=False):
    with logfile.open("ab" if append else "wb") as output:
        return subprocess.Popen(args, cwd=PROJECT, env=env, stdout=output,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)


def ensure_ports_free():
    for port in (8001, 8002):
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Windows localhost port {port} is already in use. Stop the previous server first.")


def healthy():
    script = ("curl --noproxy 127.0.0.1 -fsS --max-time 3 http://127.0.0.1:8001/health"
              " && curl --noproxy 127.0.0.1 -fsS --max-time 3 http://127.0.0.1:8002/health")
    try:
        check = subprocess.run(WSL + ["bash", "-lc", script], cwd=PROJECT, timeout=15,
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.TimeoutExpired:
        return False
    return check.returncode == 0 and check.stdout.count(b'"status":"ok"') == 2


def existing_models_match():
    for port, model in EXPECTED_MODELS.items():
        result = subprocess.run(
            WSL + ["curl", "--noproxy", "127.0.0.1", "-fsS", "--max-time", "5",
                   f"http://127.0.0.1:{port}/v1/models"], cwd=PROJECT,
            timeout=15, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode or model not in {item["id"] for item in json.loads(result.stdout)["data"]}:
            return False
    return True


def windows_models_match():
    opener = build_opener(ProxyHandler({}))
    for port, model in EXPECTED_MODELS.items():
        request = Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer replaymem-local"},
        )
        try:
            with opener.open(request, timeout=5) as response:
                model_ids = {item["id"] for item in json.load(response)["data"]}
        except (URLError, TimeoutError, ValueError, KeyError, TypeError):
            return False
        if model not in model_ids:
            return False
    return True


def run_workload(logs):
    log = logs / "run.log"
    command = WSL + ["bash", "replaymem/alfworld/run.sh", "full", "all", "--name", "full-q4"]
    for attempt in range(3):
        start_offset = log.stat().st_size if log.exists() else 0
        code = launch(command, log, append=True).wait()
        if code == 0:
            return
        with log.open("rb") as output:
            output.seek(max(start_offset, log.stat().st_size - 32768))
            tail = output.read()
        if b"Error code: 502" not in tail or b"Failed to connect to 127.0.0.1 port" not in tail:
            break
        if attempt == 2:
            break
        status("recovering", logs, "Local model connection lost. Waiting to resume from checkpoints.")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if healthy():
                break
            time.sleep(5)
        else:
            break
        with log.open("a", encoding="utf8") as output:
            output.write("\nLocal services recovered. Resuming from the last saved block.\n")
        status("running", logs, "Resuming full-q4 after a temporary connection failure")
    raise RuntimeError(f"Experiment exited with code {code}. Check run.log.")


def run(logs):
    import os

    stop = logs / "stop.flag"
    processes = []
    try:
        status("starting", logs)
        reuse_services = healthy()
        if reuse_services and not existing_models_match():
            raise RuntimeError("Existing services are serving different models.")
        reuse_windows = not reuse_services and windows_models_match()
        if not reuse_services and not reuse_windows:
            ensure_ports_free()
        if not ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            raise RuntimeError("Windows refused the keep-awake request.")
        if not reuse_services:
            if not reuse_windows:
                env = dict(os.environ, REPLAYMEM_SERVER_STOP=str(stop), REPLAYMEM_SERVER_LOGS=str(logs))
                processes.append(launch([sys.executable, "replaymem/alfworld/serve.py"],
                                        logs / "servers.log", env))
            processes.append(launch(WSL + ["python3", "replaymem/alfworld/bridge.py", "127.0.0.1",
                                           stop.relative_to(PROJECT).as_posix()], logs / "bridge.log"))
            deadline = time.monotonic() + 300
            while True:
                if any(proc.poll() is not None for proc in processes):
                    raise RuntimeError("A local service exited. Check servers.log and bridge.log.")
                if healthy():
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("CUDA services did not become ready within five minutes.")
                time.sleep(3)


        detail = "Resuming full-q4"
        if reuse_services:
            detail += " with existing services"
        elif reuse_windows:
            detail += " with existing Windows models and a new WSL bridge"
        status("running", logs, detail)
        run_workload(logs)
        status("complete", logs, str(BUILD / "full" / "full-q4" / "summary.json"))
    except (Exception, KeyboardInterrupt) as exc:
        status("failed", logs, str(exc))
        raise
    finally:
        stop.touch()
        for child in processes:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.terminate()
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def main():
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with (LOG_ROOT / "runner.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("An overnight launcher is already running.")
        logs = LOG_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        logs.mkdir()
        run(logs)


if __name__ == "__main__":
    main()
