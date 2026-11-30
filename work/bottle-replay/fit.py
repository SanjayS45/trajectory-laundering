import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
root=Path(__file__).resolve().parents[2]
rows=list(csv.DictReader((root/'outputs/Bottle motion audit/bottle-full-timeline.csv').open()))
t=np.array([float(r['seconds_from_first_pose']) for r in rows])
ref=np.argmin(abs(t-6.8))
obs={}
for side in ('left','right'):
 p=np.array([[float(r[f'{side}_raw_floor_{k}_m']) for k in 'xyz'] for r in rows])
 rot=R.from_quat([[float(r[f'{side}_raw_floor_q{k}']) for k in 'xyzw'] for r in rows])
 f=np.array([[float(r[f'{side}_tip_{k}_force_N'] or 'nan') for k in ('left','right')] for r in rows])
 mask=((t>6.5)&(t<15.6)&(f.min(axis=1)>.8))
 valid=((t>29)&(t<37.7)&(f.min(axis=1)>.8))
 obs[side]=(p,rot,mask,valid)
# Assume upright bottle, estimate grasp plane at body 7.5 cm high and cap center 17.7 cm high.
# A forward bias to midpoint models tool tips in front of both controller bodies, with trackers above the jaws.
pL,pR=[obs[s][0][ref] for s in obs]
guess=.5*(pL+pR)+[.065,0,-.065]
guess[2]=pL[2]-.06
# Unknown first contact center on body and local lever arm offsets. Fit contact moments from first grasp only.
prior=np.concatenate([obs[s][1][ref].inv().apply(guess+np.array([0,0,h])-obs[s][0][ref]) for s,h in [('left',0),('right',.102)]] + [guess])
def residual(v):
 arr=[]
 for i,(side,dz) in enumerate([('left',0),('right',.102)]):
  p,rot,mask,val=obs[side]; idx=np.flatnonzero(mask)[::8]
  e=p[idx]+rot[idx].apply(v[i*3:i*3+3])-v[6:]-[0,0,dz]
  arr.extend((e/(len(idx)**.5*.008)).ravel())
 arr.extend((v-prior)/np.r_[[.045]*6,[.045,.045,.035]])
 return arr
v=least_squares(residual,prior).x
print('fit',v.round(5))
for i,(side,dz) in enumerate([('left',0),('right',.102)]):
 p,rot,mask,val=obs[side]
 P=p+rot.apply(v[i*3:i*3+3])
 for label,m in [('fit',mask),('later',val)]:
  e=P[m]-(v[6:]+[0,0,dz]);print(side,label,len(e),np.median(e,axis=0).round(3),np.percentile(np.linalg.norm(e,axis=1),[50,95]).round(3))
 print('dir ref',((P-p)[ref]).round(3))
 direction=(P-p)[ref].copy();direction[2]=0
 direction=direction/np.linalg.norm(direction); yaw=np.rad2deg(np.arctan2(direction[1],direction[0]))
 print('yaw ref',yaw)
