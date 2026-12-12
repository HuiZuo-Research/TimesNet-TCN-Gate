"""Step-wise evaluation figures for the DTMB 5512 study."""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FixedLocator

CM = 1 / 2.54
FS = 9          # pt, all text
FS_INSET = 8    # pt, inset tick labels only

mpl.rcParams.update({
    'font.family': 'Times New Roman',
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Times New Roman',
    'mathtext.it': 'Times New Roman:italic',
    'mathtext.bf': 'Times New Roman:bold',
    'mathtext.default': 'it',
    'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
    'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
    'figure.titlesize': FS, 'legend.title_fontsize': FS,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 3.0,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
    'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6,
    'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5,
    'xtick.top': False, 'ytick.right': False,
    'axes.labelpad': 2.0,
    'lines.linewidth': 1.1, 'lines.markersize': 4.5,
    'legend.frameon': True, 'legend.edgecolor': 'black', 'legend.fancybox': False,
    'legend.framealpha': 1.0, 'legend.borderpad': 0.3, 'legend.handletextpad': 0.4,
    'legend.columnspacing': 1.2, 'legend.handlelength': 2.0, 'legend.labelspacing': 0.25,
    'patch.linewidth': 0.8,
    'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.dpi': 150,
    'axes.unicode_minus': True,
    'figure.constrained_layout.use': False,
})

# Colours sampled from the authors' original Fig. 7 (four-model figures)
NAMES = {'tcn': 'TCN', 'timesnet': 'TimesNet', 'timesnet_tcn_fixed': 'TimesNet–TCN',
         'timesnet_tcn_gate': 'TimesNet–TCN–Gate'}
COL = {'tcn': '#FF8040', 'timesnet': '#0774F8', 'timesnet_tcn_fixed': '#5CA38A',
       'timesnet_tcn_gate': '#FF0000'}
MODELS = ['tcn', 'timesnet', 'timesnet_tcn_fixed', 'timesnet_tcn_gate']
# Marker styles of the original Fig. 7; Gate = flat red dot, edge in the same red
MK = {'tcn': dict(marker='^', mfc='white', mec=COL['tcn'], ms=5.0, mew=0.8),
      'timesnet': dict(marker='o', fillstyle='left', mfc=COL['timesnet'], mfcalt='white',
                       mec=COL['timesnet'], ms=5.0, mew=0.8),
      'timesnet_tcn_fixed': dict(marker='D', fillstyle='top', mfc=COL['timesnet_tcn_fixed'],
                                 mfcalt='white', mec=COL['timesnet_tcn_fixed'], ms=4.3, mew=0.8),
      'timesnet_tcn_gate': dict(marker='o', mfc=COL['timesnet_tcn_gate'],
                                mec=COL['timesnet_tcn_gate'], ms=5.0, mew=0.5)}
# Original Fig. 7 h >= 60 shading
SHADE = '#EDF8FD'
SHADE_LINE = '#9ED9C8'
# Original Fig. 10 / 12 (scatter) and Fig. 11 / 13 (time series)
SC = {'timesnet': '#4A9E95', 'timesnet_fit': '#3DBE6A', 'gate': '#006BAC', 'gate_fit': '#1479B8'}
TS = {'timesnet': '#0066CC', 'gate': '#E64B35'}

LEADS9 = [1, 10, 20, 30, 40, 50, 60, 70, 80]
R2 = '$R^2$'
HLAB = 'Prediction step ($h$)'
NLAB = 'C4 raw observations ($N_{\\mathrm{C4}}$)'


def minor(ax, x=True, y=True, nx=2, ny=2):
    if x:
        ax.xaxis.set_minor_locator(AutoMinorLocator(nx))
    if y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(ny))


def hsteps(ax, pad=1.5):
    """x axis 1, 10, 20, ..., 80 with minor ticks at 5, 15, ..., 75."""
    ax.set_xticks(LEADS9)
    ax.xaxis.set_minor_locator(FixedLocator([5, 15, 25, 35, 45, 55, 65, 75]))
    ax.set_xlim(1 - pad, 80 + pad)


def title(ax, txt):
    ax.set_title(txt, loc='left', fontsize=FS, fontweight='bold', pad=3.0)


def top_legend(fig, handles, labels, ncol=4, y=1.0, **kw):
    leg = fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, y),
                     ncol=ncol, borderaxespad=0.1, **kw)
    leg.get_frame().set_linewidth(0.8)
    return leg


def save(fig, out, name, pad_mm=0.5):
    os.makedirs(out, exist_ok=True)
    pad = pad_mm / 25.4
    for ext in ('png', 'pdf', 'tif'):
        kw = {'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tif' else {}
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=600, bbox_inches='tight',
                    pad_inches=pad, **kw)
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = (bb.width + 2 * pad) * 2.54, (bb.height + 2 * pad) * 2.54
    plt.close(fig)
    print(f'{name}: {w:.2f} x {h:.2f} cm')
    return w, h
