"""Take the dissolution curves of one figure of the NIHS generic-drug quality review reports from the vector paths.

Usage: pdftocairo -svg -f <page> -l <page> <report.pdf> page.svg
       python3 extract.py page.svg <index of the figure on the page, top first> <y-axis maximum> <x categories> > out.json
The plot frame is the black closed path; series start at the frame's lower left corner and are listed in drawing order
(products No.1, No.2, ..., then the Orange Book curve). The x axis is categorical and equally spaced; <x categories>
gives the time of each category (minutes for the 7th-meeting report, hours for the 9th), e.g. "0,15,30,60,...".
Categories without a vertex (collinear points dropped by the PDF) are filled by linear interpolation ("filled").
"""
import re,sys,json
def paths(fn):
    s=open(fn).read(); out=[]
    for p in re.findall(r'<path ([^>]*)/>',s):
        col=re.search(r'stroke="rgb\(([^)]*)\)"',p)
        if not col: continue
        d=re.search(r'd="([^"]*)"',p).group(1)
        if 'C' in d: continue
        tr=re.search(r'transform="matrix\(([^)]*)\)"',p)
        nums=[float(x) for x in re.findall(r'-?[\d.]+',d)]
        pts=list(zip(nums[0::2],nums[1::2]))
        if tr:
            a,b,c,dd,e,f=[float(x) for x in tr.group(1).split(',')]
            pts=[(a*x+c*y+e,b*x+dd*y+f) for x,y in pts]
        c=tuple(round(float(v.strip('%'))) for v in col.group(1).split(','))
        out.append((c,pts))
    return out
def figures(fn):
    ps=paths(fn); figs=[]
    for c,pts in ps:
        if c==(0,0,0) and 5<=len(pts)<=7:
            xs=[x for x,y in pts]; ys=[y for x,y in pts]
            if max(xs)-min(xs)>150 and max(ys)-min(ys)>150:
                figs.append(dict(x0=min(xs),x1=max(xs),ytop=min(ys),ybot=max(ys),series=[]))
    for c,pts in ps:
        if len(pts)<4: continue
        for f in figs:
            x,y=pts[0]
            if abs(x-f['x0'])<1 and abs(y-f['ybot'])<1 and len(pts)>=4 and c!=(0,0,0) or (c==(0,0,0) and len(pts)>5 and abs(x-f['x0'])<1 and abs(y-f['ybot'])<1):
                f['series'].append((c,pts))
    return figs
if __name__=='__main__':
    fn,idx,ymax,cats=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),[float(v) for v in sys.argv[4].split(',')]
    f=sorted(figures(fn),key=lambda f:f['ytop'])[idx]
    res=[]
    dx=(f['x1']-f['x0'])/(len(cats)-1)
    for c,pts in f['series']:
        idx=[(x-f['x0'])/dx for x,y in pts]
        assert max(abs(i-round(i)) for i in idx)<0.05, ('off-grid',idx)
        ii=[round(i) for i in idx]
        vals=[(f['ybot']-y)/(f['ybot']-f['ytop'])*ymax for x,y in pts]
        full=[]
        for k in range(ii[-1]+1):
            j=next(j for j in range(len(ii)) if ii[j]>=k)
            if ii[j]==k: full.append(vals[j])
            else:
                a,b=ii[j-1],ii[j]; full.append(vals[j-1]+(vals[j]-vals[j-1])*(k-a)/(b-a))
        res.append(dict(color=c,t=cats[:len(full)],y=[round(v,2) for v in full],filled=sorted(set(range(ii[-1]+1))-set(ii))))
    print(json.dumps(res))
