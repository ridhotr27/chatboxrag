"""Total memory and CPU cores of this computer, with the standard library only.

Reading never fails: a value that cannot be read is ``None``. In a container this is the memory
of the host, not the limit of the container.
"""

import ctypes
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_MEMINFO = Path("/proc/meminfo")
_SYSCTL = "/usr/sbin/sysctl"
_SYSCTL_SECONDS = 2


@dataclass(frozen=True)
class Hardware:
    """What is known about this computer.

    Attributes:
        ram_bytes: Total memory; ``None`` if it could not be read.
        cpu_count: Logical CPU cores; ``None`` if unknown.
        source: What the memory was read from; empty if it could not be read.
    """

    ram_bytes: int | None
    cpu_count: int | None
    source: str = ""


class _MemoryStatus(ctypes.Structure):
    """``MEMORYSTATUSEX`` of the Windows API."""

    _fields_ = (
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    )


def parse_meminfo(text: str) -> int | None:
    """Total memory in bytes from the text of ``/proc/meminfo``."""
    match = re.search(r"^MemTotal:\s*(\d+)\s*kB\s*$", text, re.MULTILINE)
    return (int(match.group(1)) * 1024 or None) if match else None


def parse_sysctl(text: str) -> int | None:
    """Total memory in bytes from ``sysctl hw.memsize``, with or without the name."""
    match = re.fullmatch(r"\s*(?:hw\.memsize\s*[:=]\s*)?(\d+)\s*", text)
    return (int(match.group(1)) or None) if match else None


def _windows_ram() -> int | None:
    kernel32 = vars(ctypes)["windll"].kernel32  # exists only on Windows
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys) or None


def _macos_ram() -> int | None:
    result = subprocess.run(
        [_SYSCTL, "hw.memsize"],
        capture_output=True,
        text=True,
        timeout=_SYSCTL_SECONDS,
        check=True,
    )
    return parse_sysctl(result.stdout)


def _linux_ram() -> int | None:
    return parse_meminfo(_MEMINFO.read_text(encoding="ascii", errors="replace"))


def _reader(platform: str) -> tuple[Callable[[], int | None], str]:
    if platform == "win32":
        return _windows_ram, "GlobalMemoryStatusEx"
    if platform == "darwin":
        return _macos_ram, "sysctl"
    return _linux_ram, "/proc/meminfo"


def read_hardware() -> Hardware:
    """Read the memory and the number of CPU cores. Never raises."""
    read, source = _reader(sys.platform)
    ram = None
    try:
        ram = read()
    except Exception as exc:  # whatever goes wrong, the advice only loses one line
        logger.debug("the memory could not be read from %s: %s", source, type(exc).__name__)
    return Hardware(ram, os.cpu_count(), source if ram else "")
