"""Overlay the lamotrigine profiles used in the paper (Table 2; zidan_case.py) on the source figures of Zidan et al. 2025
(Fig. 2A: fast / medium / slow lots; Fig. 7: the two profiles of their check), for the author's visual check of the
digitization. Same axis calibration as zidan_digitize.py.
The source images are not kept in the repository, and neither are the overlays (copyright of the figures).
usage: python3 -I zidan_overlay.py <folder with f2.jpg and f7.jpg> <output folder>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw
from zidan_case import T7, MED, EDGE7, T2, FAST, SLOW

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def overlay(fname, x0, pxh, y0, pxp, series, outname):
    im = Image.open(os.path.join(src, fname)).convert("RGB")
    d = ImageDraw.Draw(im)
    for label, tt, vv, col in series:
        for t, v in zip(tt, vv):
            if v is None: continue
            x, y = x0 + pxh * t, y0 - pxp * v
            d.line([(x - 9, y - 9), (x + 9, y + 9)], fill=col, width=3)
            d.line([(x - 9, y + 9), (x + 9, y - 9)], fill=col, width=3)
    # spec limits as short black ticks: 2 h <= 10 %, 6 h <= 45 %, 18 h >= 80 %
    for t, v in ((2, 10), (6, 45), (18, 80)):
        x, y = x0 + pxh * t, y0 - pxp * v
        d.line([(x - 22, y), (x + 22, y)], fill=(0, 0, 0), width=2)
    im.save(os.path.join(out, outname))
    print("wrote", outname)


# Fig. 2A: fast (blue in the source), medium (red), slow (green); crosses in magenta / black / cyan for contrast
overlay("f2.jpg", 119.4, 29.53, 834.5, 6.654,
        [("fast", T2, FAST, (255, 0, 255)), ("medium (Fig. 2A reading not used; Table 2 uses Fig. 7)", [], [], (0, 0, 0)),
         ("slow", T2, SLOW, (0, 200, 200))], "overlay_fig2A_fast_slow.png")
# Fig. 7: medium lot (orange in the source) and the faster profile (dark green); crosses in blue / magenta
overlay("f7.jpg", 181.5, 38.15, 764.5, 5.833,
        [("medium", T7, MED, (0, 0, 255)), ("faster", T7, EDGE7, (255, 0, 255))], "overlay_fig7_medium_faster.png")
