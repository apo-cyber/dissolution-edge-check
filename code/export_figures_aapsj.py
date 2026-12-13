"""AAPS J (2026-12-13): convert the figures written with PAPERF_FIG_STYLE=aapsj (../figures/aapsj/*.png, 1200 dpi) to TIFF
(LZW) for upload as separate files (the guide asks for TIFF or EPS; 300 dpi for half-tones, 1200 dpi for line art;
the plots are line art and are rendered at 1200 dpi). Writes ../docs/submission/figures-aapsj/.
Order: Fig1 fig_concept.py, Fig2 fig2_premises.py, Fig3 fig3_zero_width.py, Fig4 fig_marketed.py,
GraphicalAbstract graphical_abstract_aapsj.py.
usage (from code/): for s in fig_concept fig2_premises fig3_zero_width fig_marketed; do PAPERF_FIG_STYLE=aapsj python3 $s.py; done;
python3 graphical_abstract_aapsj.py; python3 export_figures_aapsj.py"""
import os
from PIL import Image
SRC, OUT = "../figures/aapsj", "../docs/submission/figures-aapsj"
os.makedirs(OUT, exist_ok=True)
for n in ("Fig1", "Fig2", "Fig3", "Fig4", "GraphicalAbstract"):
    im = Image.open(os.path.join(SRC, n + ".png")).convert("RGB")
    im.save(os.path.join(OUT, n + ".tif"), compression="tiff_lzw", dpi=(1200, 1200))
    print(n, im.size, f"{im.size[0] / 1200:.2f} x {im.size[1] / 1200:.2f} in")
