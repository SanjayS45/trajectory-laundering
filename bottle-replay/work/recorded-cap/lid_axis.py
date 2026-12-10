from features import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R,Slerp
import sys
sys.path.insert(0,str(repo/'work/umi-demo'));from retarget import load_targets
base=root/'outputs/Cap removal/Recorded replay';f=json.loads((base/'run-fixture.json').read_text());tag=np.array(json.loads((base/'registration.json').read_text())['T_base_tag'])
F=np.load(p/'features.npy');F=F[(F[:,0]>9.45)&(F[:,0]<18.35)&(F[:,13:15].min(1)>.65)][::2]
C=np.load(p/'camera-fit.npz')['rotation'];T,X,Q,_,_=load_targets(source,f,tag,25);ref=np.loadtxt(p/'left-only/cap.csv',delimiter=',')
def orientations(yp):
 yaw,pitch,roll=np.deg2rad(yp)
 z=np.array([np.cos(yaw)*np.cos(pitch),np.sin(yaw)*np.cos(pitch),np.sin(pitch)]);x=np.array([-np.sin(yaw),np.cos(yaw),0])
 return R.from_matrix(np.column_stack([x,np.cross(z,x),z])) *R.from_euler('z',roll)
ref_ori=orientations([65,0,0]); rr=Slerp(T,R.from_quat(Q[:,1]));actual=[];world=[];times=[];draw=[]
for v in F:
 t0=v[0];ns,fn=min(frames,key=lambda x:abs((x[0]-origin)*1e-9-t0));im=cv2.imread(str(p/fn));x,y,w,h=map(int,v[7:11]);blue=cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(102,95,48),(135,255,220))
 xs=np.arange(int(x+.09*w),int(x+.91*w));ys=[]
 for xx in xs:
  idx=np.flatnonzero(blue[max(0,y-4):y+int(h*.75),xx]);ys.append(y-4+idx[0] if len(idx) else np.nan)
 ys=np.array(ys);ok=np.isfinite(ys);cx=x+(w-1)/2;rx=w*.48
 xx=xs[ok]-cx;A=np.column_stack([np.ones(len(xx)),xx,-np.sqrt(np.maximum(0,1-(xx/rx)**2))])
 res=least_squares(lambda v:A@v-ys[ok],[y+w*.27,0,w*.27],loss='soft_l1',f_scale=.7)
 cy,slope,ry=res.x
 if not .2<ry/rx<.85 or np.median(abs(res.fun))>1.4:continue
 # The projected top ellipse is the shear of an axis-aligned ellipse.
 axes=np.array([[rx,0],[slope*rx,ry]])
 u,ss,_=np.linalg.svd(axes);minor=u[:,1];minor*=np.sign(-minor[1]);ratio=ss[1]/ss[0]
 normal_cam=np.r_[minor*np.sqrt(1-ratio**2),-ratio]
 actual.append(C.T@normal_cam)
 normal=np.array([np.interp(t0,ref[:,0],col) for col in ref[:,4:7].T])
 world.append((rr(t0)*ref_ori.inv()).inv().apply(normal))
 times.append(t0)
 if len(draw)<3 and (not draw or t0-draw[-1][0]>2):
  pts=np.rint(np.column_stack([cx+rx*np.cos(np.arange(100)/100*2*np.pi),cy+rx*slope*np.cos(np.arange(100)/100*2*np.pi)+ry*np.sin(np.arange(100)/100*2*np.pi)])).astype(np.int32);cv2.polylines(im,[pts],True,(50,200,255),2);draw.append((t0,im))
actual=np.array(actual);world=np.array(world)
def residual(q):
 return (orientations([65,*q]).apply(actual)-world).ravel()
rc=least_squares(residual,[0,0],bounds=([-40,-36],[40,36]),loss='soft_l1',f_scale=.05)
print('new pitch and roll',rc.x,'count',len(world),'baseline/fit median normal error deg',*[np.degrees(2*np.arcsin(np.linalg.norm(residual(q).reshape(-1,3),axis=1)/2)).__array__().mean() for q in [[0,0],rc.x]])
cv2.imwrite(str(p/'ellipse-check.jpg'),np.hstack([cv2.resize(im,(320,240)) for _,im in draw]))
(p/'axis.json').write_text(json.dumps({'pitch_roll_deg':rc.x.tolist(),'n':len(times)}))
