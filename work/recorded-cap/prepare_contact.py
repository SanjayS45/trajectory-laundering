from features import *
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.spatial.transform import Rotation as R, Slerp
import sys,argparse
sys.path.insert(0,str(repo/'work/umi-demo'))
from retarget import load_targets
parser=argparse.ArgumentParser();parser.add_argument('--name',default='visual');parser.add_argument('--right-opening',type=float,default=0);parser.add_argument('--height',type=float,default=0);parser.add_argument('--yaw',type=float);parser.add_argument('--pitch',type=float);parser.add_argument('--roll',type=float,default=0);parser.add_argument('--learn',type=Path)
a=parser.parse_args()
base=root/'outputs/Cap removal/Recorded replay';f=json.loads((base/'run-fixture.json').read_text());tag=np.array(json.loads((base/'registration.json').read_text())['T_base_tag'])
if a.yaw is not None:f['approach_yaw_deg']['right']=a.yaw
if a.pitch is not None:f['approach_pitch_deg']['right']=a.pitch
f['approach_roll_deg']={'right':a.roll}
f['right_opening_offset_deg']=a.right_opening
T,X,Q,_,_=load_targets(source,f,tag,25)
F=np.load(p/'features.npy');camera=np.load(p/'camera-fit.npz')
meta=json.loads((p/'grip-fit.json').read_text()); landmark=np.array(meta['landmark_m']);landmark[1]+=a.height*.001
sel=(F[:,0]>9.45)&(F[:,0]<18.35)&(F[:,13:15].min(1)>.65)
def camera_pixels(rows):
 return np.column_stack([rows[:,7]+.5*(rows[:,9]-1),rows[:,8]+.55*(rows[:,10]-1)])
w0=np.median(F[sel,9]); uv0=np.median(camera_pixels(F[sel]),axis=0);s0=.039/w0
D=camera['rotation'];pos=landmark@D.T+camera['params'][3:6];z0=pos[2]
# Relative positions from cap image motion and apparent size, anchored on observed pad location.
# Reconstruct changes relative to the loaded cap, avoiding an uncalibrated absolute monocular depth.
# Use only before the filmed lift. Hold the final bias throughout lifting.
good=(F[:,0]>=9.35)&(F[:,0]<=23.8)&(F[:,9]>60)&(F[:,9]<112)
F=F[good];uv=camera_pixels(F);depth_ratio=w0/median_filter(F[:,9],5)
cam_delta=np.column_stack([s0*(uv-uv0)*depth_ratio[:,None], z0*(depth_ratio-1)])
loc=landmark+cam_delta@D
rot=Slerp(T,R.from_quat(Q[:,1]))(F[:,0]); xyz=np.column_stack([np.interp(F[:,0],T,col) for col in X[:,1,:].T])
ref=np.loadtxt(p/'left-only/cap.csv',delimiter=',')
if a.learn:
 ref=np.loadtxt(a.learn,delimiter=',')
seat=np.column_stack([np.interp(F[:,0],ref[:,0],col) for col in ref[:,1:4].T])
correction=seat-rot.apply(loc)-xyz
uniform=np.arange(9.4,23.81,.04);delta=np.column_stack([gaussian_filter1d(np.interp(uniform,F[:,0],col),3) for col in correction.T])
times=np.r_[0.,8.4,uniform[::5],23.84,25.85,30.0,T[-1]]
offset=np.vstack([np.zeros((2,3)),delta[::5],delta[-1],delta[-1],np.zeros((2,3))])
table=R.from_matrix(tag[:3,:3]).inv().apply(offset)
f['right_grasp_alignment']={'time_and_tag_xyz_m':np.round(np.column_stack([times,table]),7).tolist(),'source':'UMI006 original right-wrist footage and finger load; pre-lift correction frozen for the recorded carry'}
(p/(a.name+'.json')).write_text(json.dumps(f,indent=2))
print(a.name,'range correction mm',np.round(np.percentile(delta,[0,50,100],axis=0)*1000,1))
