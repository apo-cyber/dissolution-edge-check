"""Read the mean dissolution profiles from Zidan et al. 2025 (Eur J Pharm Biopharm 216:114874; author manuscript
PMC12961606), Fig. 2A (fast / medium / slow, USP II compendial) and Fig. 7 (the two profiles of the virtual BE check).
Usage: python3 -I zidan_digitize.py <folder with f2.jpg and f7.jpg from the PMC article page>. The images are not kept
in the repository. Axis calibration from the tick marks found in the images (Fig. 2A: t = 0 at x 119.4, 29.53 px/h,
0 % at y 834.5, 6.654 px/%; Fig. 7: t = 0 at x 181.5, 38.15 px/h, 0 % at y 764.5, 5.833 px/%). Each value is the centre
of the filled marker of that colour at the sampling time. Output in zidan_digitize.txt; values are used in zidan_case.py."""
import sys, numpy as np
from PIL import Image
D=sys.argv[1]
def run(f, x0, pxh, y0, pxp, times, colors, xmax):
    im=np.asarray(Image.open(f).convert('RGB')).astype(int)
    R,G,B=im[...,0],im[...,1],im[...,2]
    masks={'blue':(B>140)&(R<110)&(G<130),'red':(R>180)&(G<90)&(B<90),'green':(G>130)&(R<120)&(B<120),
           'orange':(R>200)&(G>100)&(G<180)&(B<100),'dgreen':(G>90)&(R<90)&(B<90)&(G-R>30)}
    out={}
    for c in colors:
        m=masks[c]; vals=[]
        for t in times:
            xc=int(round(x0+pxh*t)); w=m[:, max(0,xc-9):xc+10]
            rows=np.where(w.sum(1)>=7)[0]
            if len(rows)==0: vals.append(None); continue
            g=[[rows[0]]]
            for r in rows[1:]:
                if r-g[-1][-1]<=1: g[-1].append(r)
                else: g.append([r])
            best=max(g,key=len); yc=np.mean(best)
            vals.append(round((y0-yc)/pxp,1))
        out[c]=vals
    return out
t2=[0,0.5,1,2,3,4,6,9,12,18,24]
print('Fig2A', t2); [print(k,v) for k,v in run(D+'/f2.jpg',119.4,29.53,834.5,6.654,t2,['blue','red','green'],930).items()]
t7=[0,1,2,3,4,6,9,12,18,24]
print('Fig7', t7); [print(k,v) for k,v in run(D+'/f7.jpg',181.5,38.15,764.5,5.833,t7,['orange','dgreen'],1190).items()]
