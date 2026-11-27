"""Silent Windows desktop launcher for Mini Mobile Arm (Windows native & WSL2 ROS 2)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000
PROJECT_DIR = Path(__file__).resolve().parents[1]
TEMP_DIR = Path(r"E:\CodexData\Temp")
LOG_FILE = TEMP_DIR / "mini-mobile-arm-launcher.log"


def _log(msg: str) -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


def _show_error(title: str, text: str) -> None:
    _log(f"ERROR: {title} - {text}")
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x10)
    except Exception:
        pass


def _find_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def _wait_for_port_and_health(port_file: Path, backend_proc: subprocess.Popen, timeout_s: float = 28.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if backend_proc.poll() is not None:
            raise RuntimeError(f"后台仿真服务提前退出 (exit code {backend_proc.returncode})。")
        if port_file.is_file():
            raw = port_file.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                port = int(raw)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        if data.get("ok"):
                            return port
                except Exception:
                    pass
        time.sleep(0.25)
    raise TimeoutError("等待后台仿真服务启动超时。")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Mobile Arm 静默桌面启动器")
    parser.add_argument("--mode", choices=["windows", "wsl-ros2"], default="windows")
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--no-browser", action="store_true", help="仅测试后台启动，不弹出浏览器窗口")
    args = parser.parse_args()

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    port_file = TEMP_DIR / f"mujoco_modeling_agent_port_{args.mode}.txt"
    if port_file.exists():
        port_file.unlink()

    if args.mode == "windows":
        pyw = PROJECT_DIR / ".venv" / "Scripts" / "pythonw.exe"
        cmd = [
            str(pyw),
            str(PROJECT_DIR / "scripts" / "run_web_ui.py"),
            "--provider",
            args.provider,
            "--port",
            "0",
            "--port-file",
            str(port_file),
        ]
    else:
        wsl_port_file = f"/mnt/e/CodexData/Temp/mujoco_modeling_agent_port_{args.mode}.txt"
        bash_cmd = (
            "source /opt/ros/lyrical/setup.bash && "
            f"exec /home/zy/mujoco_modeling_agent_venv/bin/python scripts/run_web_ui.py "
            f"--ros2 --provider {args.provider} --host 127.0.0.1 --port 0 --port-file '{wsl_port_file}'"
        )
        cmd = [
            "wsl.exe",
            "-d",
            "Ubuntu",
            "--cd",
            str(PROJECT_DIR),
            "--",
            "bash",
            "-lc",
            bash_cmd,
        ]

    _log(f"Starting mode={args.mode} cmd={cmd}")
    backend_proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_DIR),
        creationflags=CREATE_NO_WINDOW,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    browser_proc: subprocess.Popen | None = None
    try:
        port = _wait_for_port_and_health(port_file, backend_proc)
        url = f"http://127.0.0.1:{port}/"
        _log(f"Backend ready at {url}")

        if args.no_browser:
            return

        browser_exe = _find_browser()
        if browser_exe is None:
            raise RuntimeError("未找到 Microsoft Edge 或 Google Chrome。")

        profile_dir = TEMP_DIR / f"mini-mobile-arm-ui-{args.mode}"
        profile_dir.mkdir(parents=True, exist_ok=True)
        browser_proc = subprocess.Popen(
            [
                browser_exe,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                "--window-size=460,860",
                "--no-first-run",
                "--no-default-browser-check",
            ]
        )

        # Synchronized supervision loop
        while True:
            if backend_proc.poll() is not None:
                _log("Backend exited; closing browser window.")
                if browser_proc.poll() is None:
                    browser_proc.terminate()
                break
            if browser_proc.poll() is not None:
                _log("Browser window closed; shutting down backend.")
                try:
                    req = urllib.request.Request(f"{url}api/shutdown", data=b"{}", method="POST")
                    urllib.request.urlopen(req, timeout=2.0).read()
                except Exception:
                    pass
                try:
                    backend_proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    backend_proc.terminate()
                break
            time.sleep(0.4)
    except Exception as exc:
        _show_error("Mini Mobile Arm 启动失败", f"{exc}\n\n详情请查看日志:\n{LOG_FILE}")
        if backend_proc.poll() is None:
            backend_proc.terminate()
        if browser_proc is not None and browser_proc.poll() is None:
            browser_proc.terminate()
        sys.exit(1)


if __name__ == "__main__":
    main()
