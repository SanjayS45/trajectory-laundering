"""Offline only. Rehearse saved lab geometry, approach and filtered motion with two UMI models.

No camera, API, job queue, serial driver or command export. The simulation continues
through flagged targets to diagnose contact. Nothing here authorizes hardware.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

from maver_mac import PROJECT_ROOT as ROOT
RUNS = ROOT / "runs"
TEAM = ROOT.parents[1] / "bottle-replay/work/umi-demo"
if __name__ == "__main__" and (RUNS / "current_session.json").exists():
    raise SystemExit("End the robot session before offline simulation.")
sys.path.insert(0, str(TEAM))
sys.path.insert(0, str(ROOT.parent))

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from maver_mac import anchor, replay, source_filter, vision
from hexfellow_deploy.robot.joints import LEFT, RIGHT, LIFT
from umi_gripper_driver import angles, facts, motion, safety
from check_recording import load_snapshot
import model
from cap import ThreadRelease

SIDES = replay.SIDES
ARM_NAMES = LEFT + RIGHT
THREAD = dict(lead_m_per_turn=.003, turns_to_release=1., bottle_geometry="separate_neck")


def normalized_location(loc, table_z=None):
    """Accept the server snapshot or the standalone bottle_vision.py format."""
    loc = dict(loc)
    if loc.get("problems"):
        raise ValueError("The saved camera measurement failed its checks")
    if "tag" in loc:
        tag = loc["tag"]
        if (tag["id"] != vision.SHEET_TAG_ID or tag["dictionary"] != vision.DICTIONARY
                or not 0 <= tag["jitter_mm"] <= 5 or not 0 <= tag["pnp_vs_stereo_mm"] <= 30
                or tag["frames"] < max(4, tag["of"]/2)):
            raise ValueError("Incorrect tag, too few observations, or inconsistent stereo")
        loc.update(tag_side_mm=tag["side_measured_mm"], tag_frames=tag["frames"],
                   tilt_deg=loc["sheet_tilt_deg"])
    if table_z is not None:
        if not np.isfinite(table_z) or table_z <= 0:
            raise ValueError("Invalid measured tabletop height")
        loc["vision_table_z_m"] = loc["table_z_m"]
        loc.update(table_z_m=table_z,table_z_source="operator measurement",
                   cap_m=[*loc["cap_m"][:2], table_z + loc["cap_height_m"]])
    return loc


def fixture(loc, yaw_deg):
    cap = np.array(loc["cap_m"], float)
    table = float(loc["table_z_m"])
    h = float(loc["cap_height_m"])
    if (not np.isfinite([*cap, table, h, yaw_deg, loc["tag_side_mm"]]).all()
            or abs(cap[2]-table-h) > .001 or h < .12 or h > .35 or loc["tag_frames"] < 4
            or loc["tilt_deg"] > 12 or not 60 < loc["tag_side_mm"] < 100):
        raise ValueError("Inconsistent tag, table or bottle measurements")
    yaw = np.deg2rad(yaw_deg)
    offset = vision.SHEET_BOTTLE_OFFSET_M * loc["tag_side_mm"] / (1000*vision.SHEET_TAG_M)
    tag = np.r_[cap[:2] - offset*np.array([np.cos(yaw), np.sin(yaw)]), table+.0003]
    return dict(sim_tag_xyz_m=tag.tolist(), sim_tag_yaw_rad=yaw, sim_lift_m=loc["lift_m"],
                black_square_m=loc["tag_side_mm"]/1000, id=vision.SHEET_TAG_ID,
                dictionary=vision.DICTIONARY, bottle_center_in_tag_m=[offset, 0, .0097],
                physics_step_s=.0005, cap_thread=THREAD)


def check_vision(loc, f, out):
    """Round-trip an ideal, already rectified pair through the team's OpenCV code."""
    class Rectified(vision.Stereo):
        def rectify(self, pair):
            return pair
    stereo = Rectified()
    T = vision.T_base_from_camera(loc["lift_m"])
    a = f["black_square_m"]/2
    corners = np.array([[-a,a,0],[a,a,0],[a,-a,0],[-a,-a,0]])
    world = Rot.from_euler("z", f["sim_tag_yaw_rad"]).apply(corners)+f["sim_tag_xyz_m"]
    eye = (world-T[:3,3]) @ T[:3,:3]
    if np.any(eye[:,2] <= 0):
        raise ValueError("Marker behind camera")
    code = cv2.aruco.generateImageMarker(model.dictionary(f["dictionary"]), f["id"], 600)
    pair = []
    for P in (stereo.P1, stereo.P2):
        uv = np.c_[eye, np.ones(4)] @ P.T
        px = (uv[:,:2]/uv[:,2:]).astype(np.float32)
        warp = cv2.getPerspectiveTransform(np.float32([[0,0],[599,0],[599,599],[0,599]]), px)
        im = cv2.warpPerspective(code, warp, vision.SIZE, borderValue=250)
        pair.append(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
    obs = vision.observe_tag([pair], stereo, T)
    xy, z, tilt = vision.bottle_from_sheet(obs, loc["cap_height_m"],
                                          vision.SHEET_BOTTLE_OFFSET_M*obs.side_stereo_m/vision.SHEET_TAG_M)
    xy[2] = loc["table_z_m"]+loc["cap_height_m"]
    cv2.imwrite(str(out/"synthetic-pair.jpg"), np.hstack(pair))
    return dict(mode="synthetic rectified stereo, not an extrinsic calibration",
                cap_m=xy.tolist(), xy_residual_mm=float(1000*np.linalg.norm(xy[:2]-loc["cap_m"][:2])),
                plane_z_m=z, tilt_deg=tilt, side_mm=1000*obs.side_stereo_m)


def build_scene(hunter, loc, f, out, edge):
    """Keep the team's bottle profile and contact shapes, resize to the logged cap height."""
    def configure(root, bottle):
        table = root.find(".//body[@name='entity_table_body']")
        table.set("pos", model.vec([edge+.60,0,loc["table_z_m"]-.75]))
        table.find("geom").set("rgba",".44 .49 .52 1")
        base = np.fromstring(bottle.get("pos"),sep=" ")
        height = loc["cap_m"][2]-base[2]
        mesh = root.find(".//mesh[@name='entity_aquafina_silhouette']")
        vertices = np.fromstring(mesh.get("vertex"),sep=" ").reshape(-1,3)
        vertices[:,2] *= height/.177
        mesh.set("vertex", model.vec(vertices.ravel()))
        bottle.find("body").set("pos",model.vec([0,0,height]))
        # The archived location includes a 10 mm spacer. Its footprint was not logged.
        ET.SubElement(root.find("worldbody"),"geom",name="spacer",type="cylinder",
                      pos=model.vec(base-[0,0,.005]),size=".048 .005",rgba=".22 .27 .3 1",
                      contype="1",conaffinity="3",friction=".8 .005 .001")
        for s, stem in zip(SIDES,model.STEMS):
            w = root.find(f".//body[@name='{stem}_link_7']")
            ET.SubElement(w,"site",name=s+"_deploy",pos=".0234819 0 .172",size=".001",rgba="0 0 0 0")
        root.find("option").set("timestep",str(f["physics_step_s"]))
    m = model.build(hunter,f,out/"lab.xml",configure_scene=configure)
    return m


def start_plan(t, joints, loc, mount):
    reach = anchor.Reach()
    reach.seed_measured(joints, joints[LIFT])
    now, tcp = {}, {}
    for s in SIDES:
        pose = reach.fk(reach.q0,s)
        p, quat = pose.translation.copy(), Rot.from_matrix(pose.rotation).as_quat()
        now[s]=(p,quat)
        tcp[s]=dict(position_m=p,quaternion_xyzw=quat)
    placement = anchor.Placement(tuple(loc["cap_m"]),hold_below_cap_m=.09)
    player = replay.Replayer(t,anchor=(placement,mount),table_z=loc["table_z_m"])
    # Resolve the mirrored CAD frame separately without changing the hardware retargeter.
    if isinstance(mount,CadMount):
        player.targets,player.pads={},{}
        for s in SIDES:
            tx,px=anchor.anchored_targets(t,placement,mount.for_side(s))
            player.targets[s],player.pads[s]=tx[s],px[s]
    else:
        player.targets,player.pads=anchor.anchored_targets(t,placement,mount)
    waypoints=[now]+player.start_path(tcp)
    # Match the operator's up/across/down path. Approximate timing for the approach only.
    dt=1/t.rate_hz
    poses={s:[] for s in SIDES}
    phase=[]
    for name,a,b in zip(("Raise","Cross","Lower"),waypoints,waypoints[1:]):
        seconds=max(max(np.linalg.norm(b[s][0]-a[s][0])/.1,
                        (Rot.from_quat(b[s][1])*Rot.from_quat(a[s][1]).inv()).magnitude()/.4)
                    for s in SIDES)
        u=np.arange(max(1,int(np.ceil(seconds/dt))))*dt/max(dt,seconds)
        for s in SIDES:
            q=Slerp([0,1],Rot.from_quat([a[s][1],b[s][1]]))(u).as_quat()
            poses[s].append(np.c_[a[s][0]+(b[s][0]-a[s][0])*u[:,None],q])
        phase.extend([name]*len(u))
    settle=round(3*t.rate_hz)
    phase.extend(["Set jaws"]*settle)
    for s in SIDES:
        p,q=player.targets[s]
        poses[s]=np.vstack([*poses[s],np.tile(np.r_[p[0],q[0]],(settle,1)),np.c_[p,q]])
    pre=len(phase)
    phase.extend(["Replay"]*len(t.t_rec))
    targets={s:(x[:,:3],x[:,3:]) for s,x in poses.items()}
    # Maintain a continuous IK solution from the measured joints through approach and replay.
    stride=max(1,round(t.rate_hz/replay.ARM_HZ))
    indices=np.unique(np.r_[np.arange(0,pre,stride),np.arange(pre,len(phase),stride),len(phase)-1])
    samples=[]
    stats={}
    for s in SIDES:
        p,q=targets[s]
        seed=reach.q0.copy()
        mats=Rot.from_quat(q[indices]).as_matrix()
        a=[]; bad=[]; errors=[]
        for k,r in zip(indices,mats):
            seed,ep,er=reach.solve(s,p[k],r,seed)
            a.append(seed[reach.idx[s]].copy())
            errors.append([ep*1000,np.rad2deg(er)])
            if ep>reach.tol_m or er>reach.tol_rad:
                bad.append(int(k))
        stats[s]=dict(checked=len(indices),misses=len(bad),approach_misses=sum(k<pre for k in bad),
                      first_miss=bad[0] if bad else None, worst_mm_deg=np.max(errors,axis=0).tolist())
        samples.append(np.stack([np.interp(np.arange(len(phase)),indices,x) for x in np.asarray(a).T],axis=1))
    arm=np.column_stack(samples)
    return dict(arm=arm,stats=stats,pre=pre,phase=np.array(phase),targets=targets,dt=dt,
                rec=np.r_[np.full(pre,np.nan),t.t_rec],pads=player.pads)


def jaws(t,plan):
    """Driver-equivalent target clamp and planner followed by Hunter's two-servo convention."""
    commands=[]; report={}
    for s,board in zip(SIDES,("003L","003R")):
        info=facts.by_name(board)
        planner=motion.GoalPlanner({sid:servo.limits for sid,servo in info.servos.items()},9.)
        planner.start(33.,33.,{i:angles.servo_steps(i,33.) for i in (1,2)})
        stats=dict(clamped=0,rate_limited=0)
        ctrl=[]
        for k,stage in enumerate(plan["phase"]):
            i=max(0,k-plan["pre"])
            if stage not in ("Set jaws","Replay"):
                o,sh=33.,0.
            else:
                o,sh=t.opening[s][i],t.shear[s][i]
            c=safety.clamp_grip(o,sh,info,"encoder")
            oc,sc=angles.jaw(c.L,c.R)
            oc=max(oc,safety.closed_floor(sc,info))
            target=angles.fingers(oc,sc)
            for w in planner.plan(k*plan["dt"],plan["dt"],target,{1:0.,2:0.}):
                planner.written(w)
            if stage=="Replay":
                stats["clamped"]+=int(abs(oc-o)>1e-8 or abs(sc-sh)>1e-8)
                stats["rate_limited"]+=int(planner.rate_limited)
            # Board degrees have negative contact offsets. CAD zero means pads together.
            op,shear=angles.jaw(*planner.setpoint())
            opening=max(0.,op-info.contact_slow_deg)
            ctrl.append(np.deg2rad([shear-(45.60-opening),shear+(45.60-opening)]))
        commands.append(ctrl)
        report[s]=stats
    return np.column_stack(commands),report


class CadMount:
    """Use both CAD frames. Each hand has its own small mirrored rotation."""
    def __init__(self,m,joints):
        d=mj.MjData(m)
        for n in ARM_NAMES:
            d.joint(n).qpos[0]=joints[n]
        mj.mj_forward(m,d)
        self.offset={}; self.axes={}
        for s in SIDES:
            tcp=d.site(s+"_deploy")
            pad=d.site(s+"_umi_tcp_fixed")
            r=tcp.xmat.reshape(3,3).T
            self.offset[s]=r@(pad.xpos-tcp.xpos)
            # G is pointing, closing, top. Hunter's site is closing, top, pointing.
            self.axes[s]=r@pad.xmat.reshape(3,3)[:,[2,0,1]]

    def for_side(self,s):
        return anchor.RobotMount(R_tcp_G=self.axes[s],pad_z_m=0.,
                                 pad_shift_g_m=tuple(self.axes[s].T@self.offset[s]))


def contacts(m):
    def label(g):
        name=m.geom(g).name
        b=m.body(m.geom_bodyid[g]).name
        for side in SIDES:
            if b.startswith(side+"_umi_"):
                return name if name.endswith("_pad") else side+"_umi"
        if b=="entity_aquafina_bottle": return "bottle"
        if b=="entity_aquafina_cap": return "cap"
        if b=="entity_table_body" or name=="spacer": return "table"
        return "other"
    return [label(i) for i in range(m.ngeom)]


def simulate(m,plan,jaw,out,loc,summary):
    d=mj.MjData(m)
    names=list(ARM_NAMES)
    qids=np.array([m.joint(n).qposadr[0] for n in names])
    vids=np.array([m.joint(n).dofadr[0] for n in names])
    armact=np.array([m.actuator("position_"+n).id for n in names])
    fingeract=[m.actuator(s+"_umi_"+f+"_servo").id for s in SIDES for f in SIDES]
    controls=np.column_stack([plan["arm"],jaw])
    ids=np.r_[armact,fingeract]
    d.qpos[qids]=plan["arm"][0]
    d.ctrl[ids]=controls[0]
    mj.mj_forward(m,d)
    for i,s in enumerate(SIDES):
        if np.linalg.norm(d.site(s+"_deploy").xpos-plan["targets"][s][0][0])>1e-5:
            raise ValueError("Measured FK differs between the deployment and CAD scene")
    thread=ThreadRelease(m,THREAD)
    labels=contacts(m)
    bottle=m.body("entity_aquafina_bottle").id
    cap=m.body("entity_aquafina_cap").id
    pads=[m.site(s+"_umi_tcp").id for s in SIDES]
    tips=[m.geom(s+"_umi_"+side+"_pad").id for s in SIDES for side in ("l","r")]
    step=round(plan["dt"]/m.opt.timestep)
    if abs(step*m.opt.timestep-plan["dt"])>1e-7: raise ValueError("Bad control rate")
    history=[]; events={}; released=None
    min_z=np.full(4,np.inf)
    # Actual hull vertices for pad-to-table distance, for locations above the table footprint.
    vertices=[]
    for gid in tips:
        mesh=m.geom_dataid[gid]
        first=m.mesh_vertadr[mesh]
        vertices.append(m.mesh_vert[first:first+m.mesh_vertnum[mesh]])
    data=mj.MjData(m)
    ff=np.empty_like(plan["arm"])
    for k,q in enumerate(plan["arm"]):
        data.qpos[qids]=q
        mj.mj_forward(m,data)
        ff[k]=data.qfrc_bias[vids]
    m.actuator_biasprm[armact,0]=ff[0]
    mj.mj_step(m,d,nstep=round(.5/m.opt.timestep))
    track=[]; hit={}; contact_frames=[]; xyz=[]; body=[]; lid=[]; theta=[]; tilt=[]
    for k in range(len(controls)):
        touched=set()
        if k:
            for j in (0.5,1.):
                m.actuator_biasprm[armact,0]=ff[k-1]*(1-j)+ff[k]*j
                d.ctrl[ids]=controls[k-1]*(1-j)+controls[k]*j
                for _ in range(step//2):
                    mj.mj_step(m,d)
                    if thread.update(d):
                        released=k
                    if d.ncon:
                        active=d.contact.geom[d.contact.dist<=0]
                        if len(active):
                            # Keep every contact pair, including short collisions between samples.
                            touched.update((active[:,0]*m.ngeom+active[:,1]).tolist())
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise RuntimeError(f"Unstable physics at {k}")
        labelset=set()
        for pair in touched:
            if pair not in hit:
                a,b=divmod(pair,m.ngeom)
                x,y=labels[a],labels[b]
                if x==y or {x,y} in ({"cap","bottle"},{"bottle","table"}):
                    hit[pair]=None
                else:
                    hit[pair]=" / ".join(sorted((x,y)))
            if hit[pair]:
                labelset.add(hit[pair])
        for name in labelset:
            entry=events.setdefault(name,dict(first=k,frames=0))
            entry["frames"]+=1
        contact_frames.append("|".join(sorted(labelset)))
        history.append(d.qpos.copy())
        xyz.append(d.site_xpos[pads].copy())
        body.append(d.xpos[bottle].copy())
        lid.append(d.xpos[cap].copy())
        theta.append(float(d.qpos[thread.yaw]/(2*np.pi)))
        tilt.append(float(np.rad2deg(np.arccos(np.clip(d.xmat[bottle,8],-1,1)))))
        track.append([np.linalg.norm(d.site(s+"_deploy").xpos-plan["targets"][s][0][k]) for s in SIDES])
        for i,gid in enumerate(tips):
            v=vertices[i]@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]
            inside=(v[:,0]>=summary["edge_m"])&(v[:,0]<=summary["edge_m"]+1.2)&(abs(v[:,1])<=.4)
            if inside.any():
                min_z[i]=min(min_z[i],v[inside,2].min()-loc["table_z_m"])
        if k%1500==0:
            print(k,len(controls),"tilt",round(tilt[-1],2),"contacts",len(events),flush=True)
    def stamp(k):
        return dict(step=int(k),stage=str(plan["phase"][k]),sim_s=round(k*plan["dt"],3),
                    recording_s=None if k<plan["pre"] else round(float(plan["rec"][k]),3))
    def first(mask):
        ids=np.flatnonzero(mask)
        return stamp(ids[0]) if len(ids) else None
    for key,event in events.items():
        event["first"]=stamp(event["first"])
    xyz=np.array(xyz)
    report={}
    for i,s in enumerate(SIDES):
        a,b=anchor.CONTACT_S[s]
        idx=(plan["rec"]>=a)&(plan["rec"]<=b)
        goal=anchor.Placement(tuple(loc["cap_m"]),.09).contact(s)
        diff=(xyz[idx,i]-goal)*1000
        report[s]=dict(median_to_original_target_mm=np.median(np.linalg.norm(diff,axis=1)),
                       offset_mm=np.median(diff,axis=0).tolist(),
                       pad_min_over_table_mm=[None if not np.isfinite(v) else round(float(v*1000),2)
                                              for v in min_z[i*2:i*2+2]],
                       peak_arm_error_mm=float(1000*np.max(np.array(track)[:,i])))
    summary.update(events=events, peak_tilt_deg=max(tilt),first_tilt_over_15=first(np.array(tilt)>15),
                   cap_released=None if released is None else stamp(released),
                   peak_turns=max(theta),hands=report,samples=len(controls),duration_s=len(controls)*plan["dt"])
    np.savez_compressed(out/"motion.npz",qpos=history,t_rec=plan["rec"],t_sim=np.arange(len(controls))*plan["dt"],
                        phase=plan["phase"],tip=xyz,bottle=body,cap=lid,tilt=tilt,turns=theta,contacts=contact_frames)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(out,summary["hands"],"tilt",max(tilt),"cap released",summary["cap_released"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hunter",type=Path,default=os.environ.get("HUNTER_DIR"))
    p.add_argument("--bottle",type=Path,default=RUNS/"replay_20261210_134030/bottle.json")
    p.add_argument("--control",type=Path,default=RUNS/"robot_api_20261210_134023/control.jsonl")
    p.add_argument("--trajectory",type=Path,default=RUNS/"replay_filtered/preview_01/trajectory.npz")
    p.add_argument("--table-z",type=float,help="measured table height, metres in robot base")
    p.add_argument("--edge-m",type=float,default=.30,help="assumed near table edge in base X")
    p.add_argument("--tag-yaw-deg",type=float,help="sheet orientation, absent from this log")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mount",choices=["nominal","cad"],default="cad")
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    if not a.hunter: p.error("Supply --hunter pointing to Hunter's MuJoCo folder")
    if a.out.exists() and any(a.out.iterdir()): p.error("Choose an empty output directory")
    a.out.mkdir(parents=True,exist_ok=True)
    j,l=load_snapshot(a.control,a.bottle)
    l=normalized_location(l,a.table_z)
    yaw=a.tag_yaw_deg
    if yaw is None and "tag" in l:
        axis=l["tag"]["y_axis_base"]
        yaw=float(np.rad2deg(np.arctan2(-axis[0],axis[1])))
    f=fixture(l,-90. if yaw is None else yaw)
    if not a.edge_m+.048 < l["cap_m"][0] < a.edge_m+1.152 or abs(l["cap_m"][1])>.35:
        p.error("Spacer is outside the simulated tabletop")
    t=replay.Trajectory.load(a.trajectory)
    audit=t.meta.get("source_filter",{})
    if audit.get("session")!=source_filter.BOTTLE_SESSION or not anchor.has_contacts(t):
        p.error("Use a filtered UMI005 session 2 trajectory with both anchor intervals")
    stereo=check_vision(l,f,a.out)
    m=build_scene(a.hunter,l,f,a.out,a.edge_m)
    cad=CadMount(m,j)
    mount=cad if a.mount=="cad" else anchor.RobotMount(pad_z_m=.005)
    plan=start_plan(t,j,l,mount)
    jaw,limits=jaws(t,plan)
    summary=dict(mode="OFFLINE ONLY",mount=a.mount,inputs=[str(x) for x in (a.control,a.bottle,a.trajectory)],
                 source=audit,location=l,fixture=f,edge_m=a.edge_m,synthetic_vision=stereo,
                 nominal_pad_m=[0,0,.005],cad_pad_m={s:v.tolist() for s,v in cad.offset.items()},
                 gripper_flags=limits,ik=plan["stats"],unmodified_finger_issues=source_filter.finger_issues(t))
    (a.out/"check.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(a.mount,plan["stats"],flush=True)
    print("Offline only. The source is a preview." if not audit.get("full") else "Offline only.")
    for s in SIDES:
        print(f"{s}: {plan['stats'][s]['approach_misses']} approach misses, "
              f"{plan['stats'][s]['misses']-plan['stats'][s]['approach_misses']} replay misses")
    print("Finger flags:",summary["unmodified_finger_issues"])
    if a.check_only: return
    simulate(m,plan,jaw,a.out,l,summary)


if __name__=="__main__":
    main()
