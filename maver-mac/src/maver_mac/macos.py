"""macOS-specific runtime support: thread priority, sleep prevention, preflight checks."""
import ctypes
import ctypes.util
import os
import re
import subprocess

QOS_CLASS_USER_INTERACTIVE = 0x21     # latency-critical (the robot components)
QOS_CLASS_USER_INITIATED = 0x19       # prompt, but below the robot components (replay streaming)
QOS_CLASS_BACKGROUND = 0x09           # slow cores, lowest priority (heavy preparation work)
_LIBC = None


def _libc():
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(ctypes.util.find_library("System") or "libSystem.dylib")
    return _LIBC


def set_thread_qos(qos_class):
    """Set the calling thread's macOS QoS class. Returns True if macOS accepted it."""
    try:
        return _libc().pthread_set_qos_class_self_np(qos_class, 0) == 0
    except (OSError, AttributeError):
        return False


def thread_qos():
    """The calling thread's QoS class, or None if it can't be read."""
    try:
        libc = _libc()
        libc.pthread_self.restype = ctypes.c_void_p
        qos, relative = ctypes.c_uint(0), ctypes.c_int(0)
        if libc.pthread_get_qos_class_np(ctypes.c_void_p(libc.pthread_self()),
                                         ctypes.byref(qos), ctypes.byref(relative)) != 0:
            return None
        return qos.value
    except (OSError, AttributeError):
        return None


def raise_thread_priority():
    """Ask macOS to schedule the calling thread as latency-critical ("user interactive" QoS).

    macOS has no POSIX real-time scheduling for normal programs; this is the
    closest supported setting. Returns True if macOS accepted it.
    """
    return set_thread_qos(QOS_CLASS_USER_INTERACTIVE)


def qos_for_new_threads(qos_class=QOS_CLASS_USER_INTERACTIVE):
    """Every thread started later through `threading` in this process sets `qos_class` on itself first.

    Needed because raise_thread_priority() only covers the thread that calls it: the robot SDK's own threads
    (its asyncio loop, KCP update/receive) and deploy's helper threads ran at default QoS, and a busy Mac delayed
    them enough for the robot to time out (2026-12-08). Uses threading.settrace: the hook runs once at the start
    of each new thread, then removes itself, so there is no tracing cost afterwards.
    """
    import sys
    import threading

    def hook(frame, event, arg):
        sys.settrace(None)
        set_thread_qos(qos_class)
        return None
    threading.settrace(hook)


def prevent_sleep():
    """Keep the Mac (and its network) awake while this process lives."""
    try:
        return subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def _run(command, timeout=10):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired) as error:
        return 1, str(error)


def wired_interfaces():
    """Map device name -> hardware port name for every port macOS knows."""
    code, text = _run(["networksetup", "-listallhardwareports"])
    ports = {}
    for block in text.split("\n\n"):
        port = re.search(r"Hardware Port: (.+)", block)
        device = re.search(r"Device: (\S+)", block)
        if port and device:
            ports[device.group(1)] = port.group(1)
    return ports


def check_power():
    code, text = _run(["pmset", "-g", "batt"])
    on_ac = "AC Power" in text
    code2, settings = _run(["pmset", "-g"])
    low_power = re.search(r"lowpowermode\s+1", settings) is not None
    ok = on_ac and not low_power
    detail = ("on AC power" if on_ac else "running on battery: plug in the charger") + \
             ("; Low Power Mode is ON: turn it off" if low_power else "")
    return ok, detail


def check_link(interface):
    if not re.fullmatch(r"[A-Za-z0-9]+", interface or ""):
        return False, f"invalid interface name: {interface!r}"
    code, text = _run(["ifconfig", interface])
    if code:
        return False, f"interface {interface} not found (plug in the Ethernet adapter; see `networksetup -listallhardwareports`)"
    if "status: active" not in text:
        return False, f"interface {interface} has no link: check the cable and that the robot is on"
    return True, f"{interface} link active"


def ping6(address, interface, count=2):
    code, text = _run(["ping6", "-c", str(count), "-i", "0.2", f"{address}%{interface}"], timeout=10)
    loss = re.search(r"([\d.]+)% packet loss", text)
    ok = code == 0 and loss is not None and float(loss.group(1)) < 100
    return ok, (f"{address} answers" if ok else f"{address} does not answer on {interface}")
