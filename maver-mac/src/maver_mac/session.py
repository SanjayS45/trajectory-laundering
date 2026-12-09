"""Build and run one robot session on macOS.

The components are hexfellow-deploy's own (ControlComponent, BackendComponent,
the interactive viewers, the dashboard), configured from deploy's
``configs/simulation.yaml`` exactly as deploy's ``cli.build`` does. What differs:

* topics are ``maver_mac.topics`` subclasses (portable lock, short names);
* each component runs in its own *spawned* process (macOS cannot use deploy's
  fork-based manager), with deploy's Python scheduling settings and the macOS
  "user interactive" thread priority;
* the MuJoCo window runs on the main thread (a macOS requirement, via mjpython);
* a local web panel / scripting API runs in a thread of the main process
  (it replaces deploy's dashboard component, which cannot be spawned).

Session modes
  drag  deploy's interactive IK: drag the red TCP spheres; lift and base locked.
  api   deploy's request path: scripted hand targets ("target"), base driving
        ("manual_base", leased), HOLD; optional lift height at startup.
"""
from dataclasses import dataclass, field
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import threading
import time
import traceback
import uuid

from . import DEPLOY_ROOT, compat, macos

SPAWN = mp.get_context("spawn")
# Deploy's control/backend loops are tuned with these settings (configs/simulation.yaml).
DEFAULT_SCHEDULING = {"hexfellow_control": {"gil_switch_s": 0.0002, "cyclic_gc": False},
                      "hexfellow_backend": {"gil_switch_s": 0.0002, "cyclic_gc": False}}
LAB_ROBOT_CONFIG = "configs/hardware/lab_robot/desktop.yaml"
SIM_CONFIG = "configs/hardware/general_ik.yaml"


FINAL_REPORTS = ("control_final.json", "backend_final.json")   # written by deploy when a component stops


@dataclass
class SessionOptions:
    backend: str = "simulation"            # "simulation" or "hardware"
    mode: str = "drag"                     # "drag" or "api"
    output: Path = None
    deployment_config: str = None
    scene: str = None                      # simulation scene YAML (deploy-relative)
    lift_height_m: float = None            # api mode only: move lift here at startup, then lock
    viewer: bool = True
    panel: bool = True                     # maver-mac panel + scripting API on :8770
    panel_port: int = 8770
    base_speed_m_s: float = 0.2            # maver-mac base-drive cap (deploy allows up to 0.4)
    base_yaw_rate_rad_s: float = 0.2       # maver-mac yaw cap (deploy allows up to 0.25)
    duration_s: float = None               # stop automatically (tests, soak runs)
    extra: dict = field(default_factory=dict)


def _watch_parent(component, parent_pid):
    """If the main process dies, stop this component (the backend then brakes the robot)."""
    while not component.stopping:
        if os.getppid() != parent_pid:
            print(f"{component.name}: main process is gone; stopping.", flush=True)
            component.signal_stop()
            return
        time.sleep(.1)


def _child_main(component, scheduling, parent_pid):
    """Entry point of every component process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent coordinates shutdown
    threading.Thread(target=_watch_parent, args=(component, parent_pid), daemon=True).start()
    compat.apply()
    macos.raise_thread_priority()
    macos.qos_for_new_threads(macos.QOS_CLASS_USER_INTERACTIVE)   # the SDK's and deploy's own threads too
    from hexfellow_deploy.scheduling import python_scheduling
    with python_scheduling(scheduling):
        if not component.initialize():
            raise RuntimeError(f"{component.name} failed to initialize")
        try:
            component.run()
        finally:
            component.clean_up()


class Session:
    def __init__(self, options: SessionOptions):
        if options.backend not in ("simulation", "hardware"):
            raise ValueError("backend must be 'simulation' or 'hardware'")
        if options.mode not in ("drag", "api"):
            raise ValueError("mode must be 'drag' or 'api'")
        if options.lift_height_m is not None and options.mode != "api":
            raise ValueError("Lift height changes are only available in api mode "
                             "(deploy's drag mode always keeps the lift at its startup height)")
        if not (0 < options.base_speed_m_s <= 0.4 and 0 < options.base_yaw_rate_rad_s <= 0.25):
            raise ValueError("Base caps must be positive and within deploy's limits (0.4 m/s, 0.25 rad/s)")
        compat.apply()
        # deploy's README runs everything with single-threaded maths libraries
        # (OMP_NUM_THREADS=1 ...); spawned children inherit these.
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        self.options = options
        self.output = Path(options.output).resolve()
        self.processes = {}
        self.components = {}
        self.topics = {}
        self.viewer = None
        self.panel = None
        self.stop_event = threading.Event()
        self._shutdown_started = threading.Event()
        self._shutdown_lock = threading.Lock()
        self.health = dict(fault=None, components={})
        self.started_s = None

    # ------------------------------------------------------------------ build
    def build(self):
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from hexfellow_deploy.runtime.utils.config_utils import build_topic_registry, register_topic_resolver
        from hexfellow_deploy.startup_lift import validate_target
        o = self.options
        self.output.mkdir(parents=True, exist_ok=False)
        os.environ["HEXFELLOW_WORKSPACE"] = str(DEPLOY_ROOT)
        os.environ["HEXFELLOW_OUTPUT"] = str(self.output)
        os.environ["HEXFELLOW_TOPIC_PREFIX"] = "hf_" + uuid.uuid4().hex[:12] + "_"
        config = OmegaConf.load(DEPLOY_ROOT / "configs/simulation.yaml")
        config.deployment_config = o.deployment_config or (LAB_ROBOT_CONFIG if o.backend == "hardware" else SIM_CONFIG)
        backend = config.interface.backend
        backend.backend = o.backend
        backend.execute = o.backend == "hardware"
        if o.scene:
            backend.scene = o.scene
        # Never start in a carrying pose: hold where the arms are (deploy's interactive behaviour).
        config.interface.control.startup_carry = False
        backend.startup_lift_m = validate_target(o.lift_height_m)
        # No cameras on macOS (ZED has no Apple Silicon SDK).
        del config.interface.camera
        config.wrist_cameras = {}
        # deploy's dashboard builds a threading.Lock in __init__ (fork-only design), so it
        # cannot be handed to a spawned process; the maver-mac panel replaces it.
        del config.interface.dashboard
        if o.mode == "drag":
            # Same wiring as hexfellow_deploy.cli.build(interactive_ik=True).
            config.topics.viewer_status = dict(_target_="hexfellow_deploy.topics.JsonTopic", prefix="${topic_prefix}")
            common = dict(name="hexfellow_ik_viewer", request="${topic:request}", feedback="${topic:feedback}",
                          status="${topic:status}", decision="${topic:decision}",
                          viewer_status="${topic:viewer_status}", output="${output}")
            if o.backend == "hardware":
                config.interface.control.interactive_hardware = True
                viewer = dict(_target_="hexfellow_deploy.hardware_interactive.HardwareIKViewer", **common)
            else:
                viewer = dict(_target_="hexfellow_deploy.interactive.InteractiveIKViewer",
                              plant_state="${topic:plant_state}", backend="simulation", **common)
        else:
            viewer = None
        # Swap every topic for its macOS subclass, keeping deploy's class and parameters.
        for name, spec in list(config.topics.items()):
            spec = OmegaConf.to_container(spec, resolve=False)
            kind = spec.pop("_target_")
            config.topics[name] = dict(_target_="maver_mac.topics.make", kind=kind, **spec)
        self.config = config
        self.topics = build_topic_registry(config.topics)
        register_topic_resolver(self.topics)
        self.components = {name: instantiate(spec) for name, spec in config.interface.items()}
        if viewer is not None and o.viewer:
            config.interface_viewer = viewer
            self.viewer = instantiate(config.interface_viewer)
        if o.backend == "hardware":
            # Build the 3D robot model before the robot connection starts (see compat).
            from hexfellow_deploy.actuation import deployment
            metadata = deployment(DEPLOY_ROOT, Path(config.deployment_config), execute=False)[3]
            compat.prebuild_hardware_display(metadata, self.output / "display_prebuilt")
        OmegaConf.save(config, self.output / "config.yaml", resolve=False)
        (self.output / "session.json").write_text(json.dumps(dict(
            backend=o.backend, mode=o.mode, deployment_config=config.deployment_config,
            lift_height_m=o.lift_height_m, base_speed_m_s=o.base_speed_m_s,
            base_yaw_rate_rad_s=o.base_yaw_rate_rad_s, deploy_root=str(DEPLOY_ROOT),
            compat_shims=["scheduling.runtime_state", "hardware.config.check_camera_sdk"]), indent=2) + "\n")
        return self

    # ------------------------------------------------------------------ run
    def start(self):
        scheduling = OmegaConfToDict(self.config.get("python_scheduling")) or DEFAULT_SCHEDULING
        for key, component in self.components.items():
            process = SPAWN.Process(target=_child_main, name=component.name,
                                    args=(component, scheduling.get(component.name, {}), os.getpid()),
                                    daemon=False)
            process.start()
            self.processes[component.name] = process
        # On Macs with few performance cores (an M1 has 4), the window, panel and
        # model building in this process must not take cores from the control and
        # backend processes (which run at "user interactive" QoS). Lower our own
        # priority; it only affects this process, not the children already started.
        try:
            os.nice(10)
        except OSError:
            pass
        self.started_s = time.monotonic()
        if self.options.panel:
            from .panel import PanelServer
            self.panel = PanelServer(self, port=self.options.panel_port)
            self.panel.start()
        self._supervisor = threading.Thread(target=self._supervise, name="supervisor", daemon=True)
        self._supervisor.start()

    def run(self):
        """Run until the window closes, Ctrl-C, a panel stop, or the duration ends."""
        try:
            self.build()
            self.start()
            if self.viewer is not None:
                self.viewer.initialize()
                try:
                    self.viewer.run()
                finally:
                    self.viewer.clean_up()
            elif self.options.viewer:
                from .display import DisplayWindow
                DisplayWindow(self).run()
            else:
                while not self.stop_event.wait(.1):
                    pass
        except KeyboardInterrupt:
            print("\nCtrl-C: stopping (the robot brakes and the session is released).", flush=True)
        finally:
            self.shutdown()
        return self.final_report()

    def request_stop(self, reason):
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()
            if self.viewer is not None:
                self.viewer.signal_stop()

    def _supervise(self):
        self._supervise_loop()
        # Stop was requested. The main thread normally shuts down now; if it is
        # stuck (e.g. a frozen window), do it from here so the robot is released.
        deadline = time.monotonic() + 5.
        while not self._shutdown_started.is_set() and time.monotonic() < deadline:
            time.sleep(.05)
        if not self._shutdown_started.is_set():
            print("Main thread unresponsive: shutting the session down from the supervisor.", flush=True)
            self.shutdown()
            print(json.dumps(self.final_report(), indent=2, default=str), flush=True)
            os._exit(1)

    def _report_fault(self, source, text):
        if self.health.get("reported_" + source):
            return
        self.health["reported_" + source] = True
        self.health["fault"] = self.health["fault"] or f"{source}: {text}"
        print(f"\nFAULT ({source}): {text}\n"
              "The robot has been braked. Close the window (or press Q / Ctrl-C) to end the session.", flush=True)

    def _check_faults(self):
        """Find a component fault however it shows. deploy publishes its final status once, with a 10 ms timeout:
        if that put fails the topic keeps saying "running" (seen 2026-12-08). So also count a bare phase "fault",
        and a component's final report (written only when it stops) appearing before a stop was requested."""
        for topic_name in ("status", "backend_status"):
            state = self.topics[topic_name].get(timeout=.001) if topic_name in self.topics else None
            if state and (state.get("fault") or state.get("phase") == "fault"):
                self._report_fault(topic_name, state.get("fault") or "phase is 'fault' (details in its final report)")
        if self.stop_event.is_set():
            return
        for name in FINAL_REPORTS:
            if self.health.get("reported_" + name):
                continue
            path = self.output / name
            if not path.exists():
                continue
            try:
                final = json.loads(path.read_text())
            except ValueError:
                continue                          # still being written: read it next time
            self._report_fault(name, final.get("fault") or final.get("shutdown_error")
                               or f"component stopped by itself (phase {final.get('phase')!r})")

    def _supervise_loop(self):
        while not self.stop_event.wait(.05):
            o = self.options
            if o.duration_s is not None and time.monotonic() - self.started_s >= o.duration_s:
                self.request_stop("duration reached")
            for name, process in self.processes.items():
                row = self.health["components"].setdefault(name, {})
                row.update(pid=process.pid, exitcode=process.exitcode, alive=process.is_alive())
                if process.exitcode is not None and not self.stop_event.is_set():
                    row["error"] = f"process exited unexpectedly with code {process.exitcode}"
                    self.health["fault"] = self.health["fault"] or f"{name}: {row['error']}"
            self._check_faults()
            viewer_status = self.topics.get("viewer_status")
            if viewer_status is not None:
                state = viewer_status.get(timeout=.001)
                if state and state.get("phase") == "closed":
                    self.request_stop("viewer closed")
            if self.health["fault"] and any(row.get("error") for row in self.health["components"].values()):
                # A component process died: nothing would keep commanding the robot safely.
                self.request_stop("component failure")
            snapshot = dict(self.health, published_s=time.monotonic())
            if "health" in self.topics:
                self.topics["health"].put(snapshot, timeout=.001)

    def shutdown(self, timeout_s=10.):
        with self._shutdown_lock:
            if self._shutdown_started.is_set():
                return
            self._shutdown_started.set()
        self.request_stop(getattr(self, "stop_reason", "shutdown"))
        if self.viewer is not None:
            self.viewer.signal_stop()
        for component in self.components.values():
            component.signal_stop()
        deadline = time.monotonic() + timeout_s
        for name, process in self.processes.items():
            if process.pid is None:
                continue
            process.join(max(.1, deadline - time.monotonic()))
            if process.is_alive():
                print(f"{name} did not stop in time; terminating it.", flush=True)
                process.terminate()
                process.join(2)
            self.health["components"].setdefault(name, {}).update(exitcode=process.exitcode, alive=False)
        if self.panel is not None:
            self.panel.stop()
        for topic in self.topics.values():
            try:
                topic.clean_up()
            except Exception:
                traceback.print_exc()
        if self.output.is_dir():
            (self.output / "component_health.json").write_text(json.dumps(self.health, indent=2, default=str) + "\n")

    def final_report(self):
        def read(name):
            path = self.output / name
            return json.loads(path.read_text()) if path.exists() else None
        control, backend = read("control_final.json"), read("backend_final.json")
        fault = (self.health.get("fault") or (control or {}).get("fault") or (backend or {}).get("fault")
                 or (backend or {}).get("shutdown_error"))
        report = dict(status="error" if fault else "ok", fault=fault,
                      stop_reason=getattr(self, "stop_reason", None), output=str(self.output),
                      backend=self.options.backend, mode=self.options.mode,
                      ticks=(control or {}).get("ticks"), generated=(control or {}).get("generated"),
                      accepted=(control or {}).get("accepted"),
                      backend_phase=(backend or {}).get("phase"),
                      missing_reports=[n for n, v in (("control_final.json", control),
                                                      ("backend_final.json", backend)) if v is None])
        if self.output.is_dir():
            (self.output / "final.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        return report


def OmegaConfToDict(value):
    if value is None:
        return None
    from omegaconf import OmegaConf
    return OmegaConf.to_container(value, resolve=True)
