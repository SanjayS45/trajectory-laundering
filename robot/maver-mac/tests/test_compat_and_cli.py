"""macOS shims, deployment loading and command-line safety gates (no robot, no processes)."""
from pathlib import Path

import pytest

from maver_mac import DEPLOY_ROOT, compat
from maver_mac.session import Session, SessionOptions


def test_runtime_state_works_on_macos():
    compat.apply()
    from hexfellow_deploy.scheduling import runtime_state
    state = runtime_state()
    assert state["realtime_guarantee"] is False and "gil_switch_s" in state


def test_lab_robot_configuration_and_research_binding_pass_unchanged():
    """deploy's own execute-mode validation (SDK pin, mapping, binding hashes) on this Mac."""
    compat.apply()
    from omegaconf import OmegaConf
    from hexfellow_deploy.cli import validate_hardware_configuration
    config = OmegaConf.load(DEPLOY_ROOT / "configs/simulation.yaml")
    config.workspace = str(DEPLOY_ROOT)
    config.deployment_config = "configs/hardware/lab_robot/desktop.yaml"
    metadata = validate_hardware_configuration(config)
    assert metadata["actuation_limits"]["dt_s"] == pytest.approx(0.01)
    # deploy's lab limits are still the ones enforced
    assert metadata["actuation_limits"]["base_linear"] <= 0.4


def test_display_models_are_lightened_only_for_drawing(tmp_path):
    compat.apply()
    import hexfellow_deploy.interactive as interactive
    assert getattr(interactive.make_display_model, "__wrapped__", None) is not None


@pytest.mark.parametrize("kwargs, message", [
    (dict(mode="drag", lift_height_m=0.3), "Lift height"),
    (dict(mode="api", base_speed_m_s=0.5), "Base caps"),
    (dict(mode="api", base_yaw_rate_rad_s=0.3), "Base caps"),
    (dict(mode="fly"), "mode"),
    (dict(backend="real"), "backend"),
])
def test_session_option_limits(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        Session(SessionOptions(output=tmp_path / "run", **kwargs))


def test_cli_real_robot_requires_both_confirmation_flags(capsys):
    from maver_mac.cli import main
    with pytest.raises(SystemExit) as exit_info:
        main(["robot", "api", "-i", "en5", "--execute"])
    assert exit_info.value.code == 2
    assert "--confirm-onsite-ready" in capsys.readouterr().err


def test_lift_target_uses_deploy_validation(tmp_path):
    session = Session(SessionOptions(mode="api", lift_height_m=0.9, output=tmp_path / "run", viewer=False))
    with pytest.raises(ValueError, match="Startup lift target"):
        session.build()
    for topic in session.topics.values():
        topic.clean_up()


def test_new_threads_get_the_requested_qos():
    # 2026-12-08: only each component's main thread was "user interactive"; the robot SDK's own threads ran at
    # default QoS and a busy Mac delayed them until the robot timed out. qos_for_new_threads covers them.
    import sys
    import threading
    from maver_mac import macos
    seen = {}

    def probe(key):
        seen[key] = (macos.thread_qos(), sys.gettrace())
    old = threading._trace_hook
    try:
        macos.qos_for_new_threads(macos.QOS_CLASS_USER_INTERACTIVE)
        t = threading.Thread(target=probe, args=("interactive",))
        t.start()
        t.join()
        macos.qos_for_new_threads(macos.QOS_CLASS_USER_INITIATED)
        t = threading.Thread(target=probe, args=("initiated",))
        t.start()
        t.join()
    finally:
        threading.settrace(old)
    assert seen["interactive"] == (macos.QOS_CLASS_USER_INTERACTIVE, None)   # and no tracing left behind
    assert seen["initiated"] == (macos.QOS_CLASS_USER_INITIATED, None)


def test_component_processes_hook_their_threads():
    import inspect
    from maver_mac import session
    src = inspect.getsource(session._child_main)
    assert src.index("qos_for_new_threads") < src.index("component.initialize()")
