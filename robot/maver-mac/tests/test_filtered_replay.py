"""Offline regressions for the source, robot state, and gated launcher."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from hexfellow_deploy.robot.joints import LEFT, RIGHT, LIFT
from maver_mac import anchor, replay, source_filter as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_now


def state():
    joints = dict(zip(LEFT + RIGHT, anchor.REST_Q["left"] + anchor.REST_Q["right"]))
    return dict(phase="running", age_s=.015, lift_m=.30, joints=joints)


def test_measured_seed_replaces_rest_and_previous_job():
    r = anchor.Reach()
    s = state()
    s["joints"][LEFT[0]] = 1.2
    r.seed_live(s)
    before = r.q0.copy()
    assert before[r.idx["left"][0]] == 1.2
    assert before[r.kin.model.joints[r.kin.model.getJointId(LIFT)].idx_q] == .30
    with pytest.raises(ValueError, match="Arm moved"):
        r.seed_live(state(), previous=before)
    r.seed_live(state())
    assert r.q0[r.idx["left"][0]] == anchor.REST_Q["left"][0]


@pytest.mark.parametrize("change", [
    {"age_s": None}, {"age_s": .11}, {"age_s": -1}, {"fault": "halt"}, {"phase": "fault"},
    {"stopping": True}, {"lift_m": float("nan")}, {"joints": {}}, {"lift_m": .31},
])
def test_invalid_live_state_cannot_start(change):
    with pytest.raises(ValueError):
        anchor.Reach().seed_live({**state(), **change}, vision_lift=.30)


def test_partial_or_conflicting_snapshot_never_falls_back_to_rest():
    r = anchor.Reach()
    q = r.q0.copy()
    j = state()["joints"]
    for bad in [{**j, LIFT: .422}, {**j, RIGHT[-1]: float("nan")}, dict(list(j.items())[:-1])]:
        with pytest.raises(ValueError):
            r.seed_measured(bad, .3)
        assert np.array_equal(r.q0, q)


def test_no_bridge_over_one_sided_refusal_or_clock_gap():
    rows = [dict(pose_log_time_ns=n*10_000_000, left_position_status=l, right_position_status="observed")
            for n,l in [(0,"review"),(1,"observed"),(2,"estimated"),(3,"review"),(4,"observed"),
                        (5,"observed"),(17,"observed"),(18,"observed"),(19,"review")]]
    assert list(sf.intervals(rows)) == [(1,3), (4,6), (6,8)]
    with pytest.raises(ValueError):
        list(sf.intervals(rows[::-1]))


def synthetic():
    t = np.arange(101)/100.
    raw = np.column_stack((t, np.zeros((len(t), 6)), np.ones(len(t))))
    rec = dict(poses={s:raw.copy() for s in (*replay.SIDES,"head")},
               encoders={s:raw[:,:3].copy() for s in replay.SIDES}, forces={}, chunks=[],info={})
    vetted = {s:raw[20:81].copy() for s in replay.SIDES}
    vetted["left"][:,1] = .12
    return rec,vetted


def test_resampling_uses_vetted_candidate_and_original_clock():
    rec, vetted = synthetic()
    t = replay.resample(rec, ".", 10., 50., vetted=vetted)
    assert np.allclose(np.linalg.norm(t.pos["left"],axis=1), .12)
    assert .2 <= t.t_rec[0] < .203 and .797 < t.t_rec[-1] <= .8
    assert not anchor.has_contacts(t)
    assert not any(t.meta["filled_tracking_gaps"].values())
    rec["encoders"]["left"] = rec["encoders"]["left"][[0,-1]]
    with pytest.raises(ValueError, match="encoder coverage"):
        replay.resample(rec, ".", 10., 50., vetted=vetted)


def test_legacy_partial_and_mismatched_takes_are_refused():
    rec, vetted = synthetic()
    t = replay.resample(rec, ".", 10., 50., vetted=vetted)
    with pytest.raises(ValueError):
        sf.require_filtered(t)
    audit = dict(schema=sf.SCHEMA, session="other", samples={"review":0}, full=False)
    t.meta["source_filter"] = audit
    with pytest.raises(ValueError):
        sf.require_filtered(t)
    audit["full"] = True
    sf.require_filtered(t)
    with pytest.raises(ValueError, match="contact windows"):
        sf.require_filtered(t, anchored=True)
    t.t_rec[20:] += .2
    with pytest.raises(ValueError, match="clock"):
        sf.require_filtered(t)


def test_gripper_limits_are_checked_before_driver_clamps():
    rec, vetted = synthetic()
    t = replay.resample(rec, ".", 10., 50., vetted=vetted)
    for s in replay.SIDES:
        t.opening[s][:] = 15
        t.shear[s][:] = 0
    assert not sf.finger_issues(t)
    t.shear["right"][10] = 25
    assert len(sf.finger_issues(t)) == 2


def test_rejected_audit_stops_before_hardware_or_job(monkeypatch, tmp_path):
    (tmp_path/"decision.json").write_text(json.dumps({"full_source":"blocked"}))
    monkeypatch.setattr(sys,"argv",["run_now.py","--prepared",str(tmp_path),"-i","stub",
                                   "--cap-height",".185","--table-z",".67","--jaws-empty","--confirm-onsite-ready"])
    monkeypatch.setattr(run_now,"inspect_setup",lambda *_:pytest.fail("contacted hardware"))
    monkeypatch.setattr(run_now,"ensure_server",lambda *_:pytest.fail("started server"))
    with pytest.raises(SystemExit,match="blocked"):
        run_now.main()


def test_direct_and_queued_launch_refuse_unaudited_file_before_session(tmp_path, monkeypatch):
    from maver_mac import api
    from types import SimpleNamespace
    def offline(*args, **kwargs):
        raise api.MaverError("offline test")
    monkeypatch.setattr(api.MaverClient, "state", offline)
    import replay_umi as cli
    rec, vetted = synthetic()
    path = tmp_path / "raw.npz"
    replay.resample(rec, ".", 10., 50., vetted=vetted).save(path)
    monkeypatch.setattr(cli, "wait_for_session", lambda: pytest.fail("opened a session"))
    monkeypatch.setattr(cli, "print_report", lambda *_: None)
    args = SimpleNamespace(trajectory=path, confirm_onsite_ready=True, jaws_empty=True, cap=[.4,0,.9],
                           arms_only=True, grippers_only=False, grip=None, start_at=0., duration=None,
                           scale=1., sim_grippers=False)
    for fn in (cli.cmd_run, cli.cmd_serve):
        with pytest.raises(ValueError, match="Unfiltered"):
            fn(args)


def test_fresh_preparation_cannot_overwrite_an_older_run(tmp_path):
    existing = tmp_path/"trajectory.npz"
    existing.write_bytes(b"prior run")
    with pytest.raises(ValueError, match="Refusing to mix"):
        sf.prepare("unused", tmp_path)
    assert existing.read_bytes() == b"prior run"


def test_preflight_checks_segment_rows_even_with_stale_pass(tmp_path):
    decision = dict(session="test", full_source="passed", review=[],
                    samples=dict(observed=4, estimated=0, review=0))
    (tmp_path / "decision.json").write_text(json.dumps(decision))
    segments = tmp_path / "segments.csv"
    header = "hand,first_sample_s,last_sample_s,samples,filter_action\n"
    clean = "left,0,0.1,2,kept\nright,0,0.1,2,kept\n"
    segments.write_text(header + clean)
    sf.check_prepared_source(tmp_path, "test")
    with pytest.raises(ValueError, match="inconsistent"):
        sf.check_prepared_source(tmp_path, "other")
    segments.write_text(header + clean + "left,25.011557335,26.678473178,151,withheld_for_review\n")
    with pytest.raises(ValueError, match="left 25.012–26.678 s .*151 withheld samples"):
        sf.check_prepared_source(tmp_path, "test")
