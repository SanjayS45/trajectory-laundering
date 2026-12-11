"""Read-only helpers and the conditions that must prevent launcher startup."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lab_check
import run_now


def telemetry(soc=200, charging=False, age=50, voltage=25.1, warning=None):
    return {"devices": {"base": {"age_ms": age, "warning": warning,
            "battery": {"thousandth": soc, "charging": charging, "voltage": voltage}}}}


@pytest.mark.parametrize("power", [
    {}, telemetry(199), telemetry(1001), telemetry(None), telemetry(charging=True),
    telemetry(charging=None), telemetry(age=1500), telemetry(age=-1), telemetry(voltage=0),
    telemetry(warning="low"), telemetry(float("nan")), telemetry(voltage=float("inf")),
])
def test_missing_or_low_power_stops(power):
    with pytest.raises(ValueError):
        lab_check.check_battery(power)


@pytest.mark.parametrize("soc", [200, 700, 1000])
def test_valid_charge(soc):
    assert lab_check.check_battery(telemetry(soc)) == soc / 10


def test_no_link_no_monitor_or_session(monkeypatch, tmp_path):
    monkeypatch.setattr(lab_check, "ROOT", tmp_path)
    monkeypatch.setattr(lab_check.macos, "check_power", lambda: (True, "AC"))
    monkeypatch.setattr(lab_check.macos, "wired_interfaces", lambda: {"en5": "USB LAN", "en0": "Wi-Fi"})
    monkeypatch.setattr(lab_check.macos, "check_link", lambda i: (i == "en0", ""))
    monkeypatch.setattr(lab_check.port, "find_port", lambda uid: "/dev/mock")
    def inventory(cmd, **kwargs):
        assert cmd[0] == "ioreg"
        return type("Inventory", (), {"stdout":"ZED 2i@mock"})()
    monkeypatch.setattr(lab_check.subprocess, "run", inventory)
    with pytest.raises(ValueError, match="Ethernet"):
        lab_check.inspect_setup()


def test_launcher_requires_user_confirmation(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_now.py", "-i", "en5", "--cap-height", "0.175",
                                      "--table-z", "0.67", "--jaws-empty"])
    monkeypatch.setattr(run_now, "inspect_setup", lambda *a: pytest.fail("started"))
    with pytest.raises(SystemExit) as stopped:
        run_now.main()
    assert stopped.value.code == 2


def test_failed_power_check_never_starts_server(monkeypatch, tmp_path):
    prepared = tmp_path / "runs/replay_prepared"
    prepared.mkdir(parents=True)
    (prepared/"trajectory.npz").touch()
    monkeypatch.setattr(run_now, "PROJECT", tmp_path)
    monkeypatch.setattr(run_now, "SESSION_FILE", tmp_path/"current_session.json")
    monkeypatch.setattr(sys, "argv", ["run_now.py", "-i", "en5", "--cap-height", "0.175",
                                      "--table-z", "0.67", "--confirm-onsite-ready", "--jaws-empty"])
    monkeypatch.setattr(run_now, "inspect_setup", lambda *a: lab_check.check_battery(telemetry(190)))
    monkeypatch.setattr(run_now, "ensure_server", lambda: pytest.fail("started"))
    with pytest.raises(SystemExit, match="at least 20%"):
        run_now.main()
