"""Time hexfellow-deploy's IK step alone on this Mac (no processes, no simulator).

    .venv/bin/python scripts/ik_speed.py

Builds the same executor the control process uses, seeds it with the startup pose,
then alternates the left-hand target by +-5 cm and times executor.tick().
"""
import json
import os
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from pathlib import Path  # noqa: E402

from maver_mac import DEPLOY_ROOT, compat, macos  # noqa: E402
from maver_mac.timing import percentiles  # noqa: E402


def main(steps=3000):
    compat.apply()
    qos = macos.raise_thread_priority()
    from hexfellow_deploy.actuation import deployment
    from hexfellow_deploy.workspace import activate, build_shared_executor
    from hexfellow_deploy.robot.joints import JOINTS
    activate(str(DEPLOY_ROOT))
    _, _, profile, metadata = deployment(DEPLOY_ROOT, Path("configs/hardware/general_ik.yaml"), execute=False)
    dt = metadata["actuation_limits"]["dt_s"]
    executor = build_shared_executor(metadata, dt)
    ik = executor.ik
    q = dict(zip(JOINTS, ik.core.nominal_q[:len(JOINTS)] if hasattr(ik.core, "nominal_q") else [0.0] * len(JOINTS)))
    now = time.monotonic()
    measured = dict(timestamp_s=now, joint_positions=q, joint_velocities={n: 0. for n in JOINTS},
                    gripper_state={"left": "absent", "right": "absent"})
    received = {g: now for g in ("left", "right", "theta", "base")}
    ik.control_clock = time.monotonic
    ik.feedback_provider = lambda m: {g: m["timestamp_s"] for g in received}
    ik.initialize_reference(measured, stationary_reference=True)
    times, core_times = [], []
    original_step = ik.core.step

    def timed_step(*a, **k):
        t = time.perf_counter()
        try:
            return original_step(*a, **k)
        finally:
            core_times.append(1000 * (time.perf_counter() - t))
    ik.core.step = timed_step
    for i in range(steps):
        now = time.monotonic()
        measured = dict(measured, timestamp_s=now)
        started = time.perf_counter()
        command, diagnostic = executor.tick(measured)
        times.append(1000 * (time.perf_counter() - started))
        # Feed the reference back as the "measurement" (perfect tracking).
        measured = dict(measured, joint_positions={n: command[n] for n in JOINTS if n in command} | {
            n: measured["joint_positions"][n] for n in JOINTS if n not in command})
        time.sleep(max(0., dt - (time.monotonic() - now)))
    result = dict(qos_user_interactive=qos, profile=profile.profile_id, steps=steps,
                  tick_ms=percentiles(times[200:]),
                  core_step_ms=percentiles(core_times[200:]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
