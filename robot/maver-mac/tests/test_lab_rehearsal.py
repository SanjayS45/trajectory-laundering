"""No hardware. Exercise the saved inputs and the read-only lab path."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recheck_lab as check
import lab_rehearsal as lab
from render_rehearsal import video_indices


def observation():
    return dict(lift_m=.3,cap_height_m=.185,cap_m=[.4852,.0031,.855],table_z_m=.67,
                tag_frames=8,tag_side_mm=79.7,tilt_deg=2.6,problems=[])


def test_round_trip_marker(tmp_path):
    loc=observation()
    f=lab.fixture(loc,-90)
    result=lab.check_vision(loc,f,tmp_path)
    assert result["xy_residual_mm"] < 5
    assert abs(result["plane_z_m"]-.67)<.005
    assert abs(result["side_mm"]-79.7)<2


def test_standalone_camera_and_measured_table():
    loc=observation()
    tag=dict(id=0,dictionary="DICT_4X4_50",frames=7,of=8,jitter_mm=.5,pnp_vs_stereo_mm=3,
             side_measured_mm=79.7)
    loc.update(tag=tag, sheet_tilt_deg=2.,table_z_m=.683,cap_m=[.48,0,.868])
    new=lab.normalized_location(loc,.67)
    assert new["cap_m"]==pytest.approx([.48,0,.855])
    assert new["vision_table_z_m"]==.683 and new["tag_frames"]==7
    for bad in [{"id":17},{"frames":1},{"pnp_vs_stereo_mm":32},{"jitter_mm":float("nan")}]:
        with pytest.raises(ValueError):
            lab.normalized_location({**loc,"tag":{**tag,**bad}})


def test_bad_or_inconsistent_vision_cannot_supply_scene():
    with pytest.raises(ValueError):
        lab.normalized_location({**observation(),"problems":["tilted"]})
    for change in [{"tag_frames":2},{"tag_side_mm":0},{"tilt_deg":15},{"table_z_m":.6}]:
        with pytest.raises(ValueError):
            lab.fixture({**observation(),**change},-90)


def monitor():
    return dict(devices={s:dict(age_ms=2.,parking_stop=None)
                         for s in ("left","right","theta","base")},
                lift_m=.30,left_rad=[.2]*7,right_rad=[.3]*7)


def test_monitor_rejects_partial_stale_or_stopped():
    row=monitor()
    assert len(check.snapshot(row)["measured"]["joint_positions"])==15
    row["devices"]["right"]["age_ms"]=130
    with pytest.raises(ValueError):
        check.snapshot(row)
    row=monitor()
    row["devices"]["theta"]["parking_stop"]="active"
    with pytest.raises(ValueError):
        check.snapshot(row)
    with pytest.raises(ValueError):
        check.snapshot({**monitor(),"left_rad":[0]*6})
    with pytest.raises(ValueError):
        check.snapshot({**monitor(),"lift_m":np.nan})


def test_active_session_stops_before_monitor(tmp_path,monkeypatch):
    monkeypatch.setattr(check,"RUNS",tmp_path)
    (tmp_path/"current_session.json").touch()
    with pytest.raises(ValueError,match="session"):
        check.no_session()


def test_capture_uses_only_read_only_tools_and_explicit_lift(monkeypatch,tmp_path):
    import lab_check
    calls=[]
    monkeypatch.setattr(lab_check,"inspect_setup",lambda i:"enTest")
    monkeypatch.setattr(lab_check,"check_battery",lambda row:75.)
    monkeypatch.setattr(check,"RUNS",tmp_path)
    def fake(cmd,**kw):
        calls.append(cmd)
        if cmd[1]=="monitor":
            (tmp_path/"monitor.jsonl").write_text(json.dumps(monitor())+"\n")
        return SimpleNamespace(returncode=0,stdout="ok",stderr="")
    monkeypatch.setattr(check.subprocess,"run",fake)
    args=SimpleNamespace(cap_height=.185,table_z=.67,interface=None)
    path,_=check.capture(args,tmp_path)
    assert len(calls)==2 and calls[0][1]=="monitor" and calls[1][2]=="locate"
    assert calls[1][calls[1].index("--lift")+1]=="0.3"
    assert all("--execute" not in cmd for cmd in calls)
    assert json.loads(path.read_text())==check.snapshot(monitor())


def test_comparison_clock_is_monotonic_and_keeps_last_sample():
    t=np.arange(3.046,25.,.002)
    tr=np.r_[np.full(470,np.nan),t]
    idx=video_indices({"t_sim":np.arange(len(tr))*.02,"t_rec":tr})
    assert idx[0]==0 and idx[-1]==len(tr)-1 and np.all(np.diff(idx)>=0)
    assert ((tr[idx]>=3.48)&(tr[idx]<3.87)).sum()>130
