"""Reading memory and CPU cores, without looking at the computer the tests run on."""

import ctypes
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import chatboxrag.hardware as hardware
from chatboxrag.hardware import Hardware, parse_meminfo, parse_sysctl, read_hardware

MEMINFO = """MemTotal:       16307312 kB
MemFree:         1203948 kB
MemAvailable:    9120344 kB
SwapTotal:       2097148 kB
"""


@pytest.fixture(autouse=True)
def cores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os.cpu_count", lambda: 6)


def on(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(hardware, "sys", SimpleNamespace(platform=platform))


def test_parse_meminfo() -> None:
    assert parse_meminfo(MEMINFO) == 16307312 * 1024
    for text in ("", "MemFree: 12 kB", "MemTotal: lots kB", "MemTotal: 0 kB", "MemTotal: 12"):
        assert parse_meminfo(text) is None


def test_parse_sysctl() -> None:
    assert parse_sysctl("hw.memsize: 17179869184\n") == 17179869184
    assert parse_sysctl("17179869184\n") == 17179869184
    for text in ("", "hw.memsize: ", "sysctl: unknown oid 'hw.memsize'", "0"):
        assert parse_sysctl(text) is None


def test_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    on(monkeypatch, "linux")
    file = tmp_path / "meminfo"
    monkeypatch.setattr(hardware, "_MEMINFO", file)
    assert read_hardware() == Hardware(None, 6, "")  # no such file
    file.write_text(MEMINFO, encoding="ascii")
    assert read_hardware() == Hardware(16307312 * 1024, 6, "/proc/meminfo")


def test_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    on(monkeypatch, "darwin")
    calls: list[Any] = []

    def run(command: list[str], **options: Any) -> Any:
        calls.append((command, options["timeout"]))
        return SimpleNamespace(stdout="hw.memsize: 8589934592\n")

    monkeypatch.setattr("subprocess.run", run)
    assert read_hardware() == Hardware(8589934592, 6, "sysctl")
    assert calls == [(["/usr/sbin/sysctl", "hw.memsize"], 2)]

    def fail(*args: Any, **options: Any) -> Any:
        raise subprocess.TimeoutExpired("sysctl", 2)

    monkeypatch.setattr("subprocess.run", fail)
    assert read_hardware() == Hardware(None, 6, "")


@pytest.mark.parametrize(("works", "expected"), [(1, 34359738368), (0, None)])
def test_windows(monkeypatch: pytest.MonkeyPatch, works: int, expected: int | None) -> None:
    on(monkeypatch, "win32")

    def fill(pointer: Any) -> int:
        status = pointer._obj
        assert status.dwLength == ctypes.sizeof(status) == 64
        status.ullTotalPhys = 34359738368
        return works

    kernel32 = SimpleNamespace(GlobalMemoryStatusEx=fill)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False)
    found = read_hardware()
    assert found.ram_bytes == expected and found.cpu_count == 6
    assert found.source == ("GlobalMemoryStatusEx" if works else "")


def test_nothing_can_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    on(monkeypatch, "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(), raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert read_hardware() == Hardware(None, None, "")
