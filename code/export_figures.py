"""(J Pharm Innovation version, 2026-11; the AAPS J version uses export_figures_aapsj.py.) Export the four figures of the paper as TIFF (600 dpi, LZW) for submission, named as J Pharm Innovation asks
(Fig1.tif ...).
EPS was tried first but drops transparency (the grey specification bars came out solid black).
Runs each figure script with Figure.savefig redirected: the PNG used by the manuscript build is left untouched and a
TIFF is written to the folder set in OUT. Fig. 1 = fig2_premises.py, Fig. 2 = fig3_zero_width.py (numbers follow
the order of first citation in the text).
usage (from code/): python3 export_figures.py"""
import os, runpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure

OUT = "../docs/submission/figures"
os.makedirs(OUT, exist_ok=True)
MAP = {"fig2_premises.png": "Fig1", "fig3_zero_width.png": "Fig2"}
SCRIPTS = ["fig2_premises.py", "fig3_zero_width.py"]
_orig = matplotlib.figure.Figure.savefig


def _save(self, fname, *a, **k):
    base = os.path.basename(str(fname))
    if base in MAP:
        k.pop("dpi", None)
        w, h = self.get_size_inches()                      # final size: 174 mm (6.85 in) wide, so that the lettering
        nleg = 0                                            # keeps its point size (guide: 8-12 pt at final size);
        for ax in self.axes:                                # legends move below each panel so they do not cover data
            import textwrap
            ax.set_title("\n".join(textwrap.wrap(ax.get_title(), 42)), fontsize=8)
            ax.xaxis.label.set_fontsize(8); ax.yaxis.label.set_fontsize(8)
            ax.tick_params(labelsize=7.5)
            leg = ax.get_legend()
            if leg is not None:
                hs, ls = ax.get_legend_handles_labels()
                leg.remove()
                ax.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7, frameon=False, ncol=1)
                nleg = max(nleg, len(ls))
        self.set_size_inches(6.85, h * 6.85 / w + 0.16 * nleg + 0.3)
        self.tight_layout(w_pad=2.0)
        k["bbox_inches"] = "tight"
        tmp = os.path.join(OUT, MAP[base] + "_tmp.png")
        _orig(self, tmp, format="png", dpi=600, facecolor="white", **k)
        from PIL import Image
        im = Image.open(tmp).convert("RGB")
        im.save(os.path.join(OUT, MAP[base] + ".tif"), compression="tiff_lzw", dpi=(600, 600))
        im.resize((im.size[0] // 2, im.size[1] // 2)).save(os.path.join(OUT, MAP[base] + ".png"), dpi=(300, 300))  # for the Word manuscript
        os.remove(tmp)
        print("wrote", MAP[base] + ".tif", "from", base)
    else:
        _orig(self, fname, *a, **k)


matplotlib.figure.Figure.savefig = _save
for sc in SCRIPTS:
    runpy.run_path(sc, run_name="__main__")
