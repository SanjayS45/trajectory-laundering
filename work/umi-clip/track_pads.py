"""Locate the two turquoise jaw pads in the UMI005 bottle clip's forward-facing cameras."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageFilter, ImageDraw

ROOT = Path(__file__).resolve().parent
def pad_centers(path):
    image = Image.open(path)
    width, height = image.size
    y_top, y_bottom = round(.46*height), round(.67*height)
    crop = image.crop((0, y_top, width, y_bottom))
    h, s, v = np.asarray(crop.convert('HSV')).astype(float).transpose(2,0,1)
    # The rubber pads are bright cyan, while the bottle cap is a darker blue.
    green = np.asarray(crop)[:,:,1]
    mask = (h >= 126) & (h <= 147) & (s >= 72) & (v >= 145) & (green >= 120)
    density = np.asarray(Image.fromarray(np.uint8(mask)*255).filter(ImageFilter.GaussianBlur(7))).astype(float)/255
    left_x = np.arange(round(width*.13),round(width*.468))
    right_x = np.arange(round(width*.516),round(width*.85))
    # Jaw roots straddle the optical axis. Use both pads to disambiguate the bottle graphics.
    ys = np.arange(y_top,y_bottom)
    yc = height*.556
    scores = density - ((ys[:, None]-yc)/(height*.26))**2
    yl=scores[:,left_x].argmax(axis=0); yr=scores[:,right_x].argmax(axis=0)
    left_score=scores[yl,left_x];right_score=scores[yr,right_x]
    mismatch=(left_x[:,None]+right_x[None,:]-.983*width)/(width*.055)
    pair_score=left_score[:,None]+right_score[None,:]-.13*mismatch**2
    il,ir=np.unravel_index(pair_score.argmax(),pair_score.shape)
    centers=[]
    for x,y in [(left_x[il],yl[il]),(right_x[ir],yr[ir])]:
        yy,xx=np.ogrid[:mask.shape[0],:width]
        local=mask & (((xx-x)/22)**2+((yy-y)/23)**2<=1)
        ym,xm=np.nonzero(local)
        centers.append((round(xm.mean()),round(ym.mean())+y_top,float(density[y,x])))
    return centers
def main():
    anchors={}
    for folder in sorted(ROOT.glob('20261121*/')):
        meta=json.loads((folder/'meta.json').read_text())
        for camera in ['left','right']:
            for _, name in meta['cams'][camera]:
                path=folder/name; anchors[str(path.relative_to(ROOT))]=pad_centers(path)
    (ROOT/'pad-centers.json').write_text(json.dumps(anchors))
    grid=Image.new('RGB',(5*250,6*202),'white')
    for side_index,side in enumerate(['left','right']):
        keys=[k for k in anchors if '/'+side+'-' in k]
        ordered=sorted(keys,key=lambda k:min(p[2] for p in anchors[k]))
        print(side,len(keys),'lowest scores',[(k,round(min(p[2] for p in anchors[k]),2)) for k in ordered[:4]])
        selection=ordered[:4]+[keys[i] for i in np.linspace(0,len(keys)-1,11).astype(int)]
        for i,k in enumerate(selection):
            im=Image.open(ROOT/k).convert('RGB');d=ImageDraw.Draw(im)
            for x,y,p in anchors[k]:
                d.ellipse([x-5,y-5,x+5,y+5],outline='white',width=2); d.point((x,y),'black')
            im.thumbnail((250,185)); xx=(i%5)*250; yy=(side_index*3+i//5)*202
            grid.paste(im,(xx,yy));ImageDraw.Draw(grid).text((xx+4,yy+185),k.split('/')[-1],fill='black')
    grid.save(ROOT/'pad-check.jpg',quality=92)
if __name__=='__main__':main()
