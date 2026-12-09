"""Runtime shims that let hexfellow-deploy run on macOS.

No hexfellow-deploy file is edited. These replace two functions in memory, in
our own processes only:

1. ``hexfellow_deploy.scheduling.runtime_state`` calls Linux-only
   ``os.sched_getaffinity``. It is diagnostics only (it records CPU affinity in
   reports). The replacement records the same Python settings and marks the
   Linux-only fields as unavailable.
2. ``hexfellow_deploy.hardware.config.check_camera_sdk`` imports the ZED /
   RealSense Python SDKs. Those SDKs do not exist for Apple Silicon, and maver-mac
   never opens a camera. The replacement records that cameras are not used and
   returns. Every other deployment check (SDK version, research binding,
   mapping, calibration files, limits) still runs unchanged.
3. ``make_display_model`` (display copies of the robot used only for drawing)
   gets shadows and reflections switched off, to save CPU on 4-performance-core
   Macs. Physics and control models are not affected.
"""
import gc
import os
import sys

_applied = False
CAMERA_NOTE = "camera SDK not checked: maver-mac runs without cameras on macOS"


def runtime_state():
    return dict(gil_switch_s=sys.getswitchinterval(), cyclic_gc=gc.isenabled(),
                affinity=None, scheduler="macos (no POSIX real-time scheduling)",
                priority=None, realtime_guarantee=False)


def _skip_camera_sdk(config):
    return CAMERA_NOTE


def lighten_display(model):
    """Cheaper on-screen rendering: no shadows or reflections.

    Display models are copies used only for drawing (deploy builds them
    separately from the simulated plant), so this never changes physics or control.
    """
    model.light_castshadow[:] = 0
    model.mat_reflectance[:] = 0
    model.vis.quality.shadowsize = 0
    return model


def _robot_key(metadata):
    import json
    return metadata["robot"]["urdf"], json.dumps(metadata["robot"]["assembly"], sort_keys=True, default=str)


def prebuild_hardware_display(metadata, output):
    """Build the real-robot display model now, before the robot connection starts.

    deploy builds it (URDF conversion, meshes) only once the controller is running,
    i.e. while the robot is under live 100 Hz control. On a 4-performance-core Mac
    that CPU burst delayed the control loop and deploy braked the robot. Later calls
    for the same robot get a fresh copy of this model instead of a rebuild.
    """
    import copy
    import mujoco
    import hexfellow_deploy.hardware_interactive as hardware_interactive
    original = getattr(hardware_interactive.make_hardware_display, "__wrapped__",
                       hardware_interactive.make_hardware_display)
    built, _ = original(metadata, output)
    key = _robot_key(metadata)

    def cached(meta, out):
        if _robot_key(meta) != key:
            return original(meta, out)
        model = copy.deepcopy(built)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data
    cached.__wrapped__ = original
    hardware_interactive.make_hardware_display = cached
    return built


def _light(factory):
    def wrapped(*args, **kwargs):
        model, data = factory(*args, **kwargs)
        return lighten_display(model), data
    wrapped.__wrapped__ = factory
    return wrapped


def apply():
    """Install the shims. Safe to call more than once."""
    global _applied
    if _applied:
        return
    import hexfellow_deploy.scheduling as scheduling
    import hexfellow_deploy.hardware.config as hardware_config
    import hexfellow_deploy.interactive as interactive
    import hexfellow_deploy.hardware_interactive as hardware_interactive
    scheduling.runtime_state = runtime_state
    hardware_config.check_camera_sdk = _skip_camera_sdk
    # 3. Display-only: deploy's viewers draw with shadows/reflections, which on an
    #    M1 (4 performance cores) takes CPU time from the control processes.
    #    (hardware_interactive imported the function by name, so patch both modules;
    #    its make_hardware_display calls that patched name.)
    interactive.make_display_model = _light(interactive.make_display_model)
    hardware_interactive.make_display_model = _light(hardware_interactive.make_display_model)
    # The simulator viewer refuses to start without an X11 DISPLAY variable.
    # macOS draws MuJoCo windows through Cocoa (mjpython), not X11.
    os.environ.setdefault("DISPLAY", "macos-cocoa")
    _applied = True
