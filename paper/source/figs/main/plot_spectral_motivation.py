"""Figure 1: different band allocations can share an aggregate temporal scale.

The two allocations are schematic, not experimental measurements. Their
nonnegative variance fractions sum to one; multiplying both by the same
variance curve yields identical aggregate scales under diagonal aggregation.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica'],
    'font.size': 9.5, 'text.usetex': True,
    'text.latex.preamble': (
        r'\usepackage{fix-cm}\usepackage[T1]{fontenc}'
        r'\usepackage{newtxtext}\usepackage{amsmath}'
    ),
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
})
BLUE, ORANGE, GREEN = '#80AED3', '#FFB37D', '#91C185'
INK, MUTED, GRID = '#2B2F34', '#59616B', '#D8DDE2'
FRACTIONS = np.array([[.75, .15, .10], [.10, .15, .75]])


def main():
    t = np.linspace(0, 1, 220)
    scale = 1 + .22*np.sin(2*np.pi*(.85*t-.1)) + .16*t
    band_variances = FRACTIONS[:, :, None] * scale[None, None, :]**2
    assert np.allclose(np.sqrt(band_variances.sum(axis=1)), scale)

    # Coordinates are points at the final 3.3125-inch column width.
    fig = plt.figure(figsize=(3.3125, 1.50))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 238.5), ylim=(0, 108))
    ax.axis('off')
    ax.text(65, 100, r'\textbf{Band allocation}', ha='center', va='center', fontsize=9.5)
    ax.text(190, 100, r'\textbf{Temporal scale}', ha='center', va='center', fontsize=9.5)

    centers = [35, 70, 105]
    for row, (letter, baseline) in enumerate([('A', 61), ('B', 21)]):
        ax.text(9, baseline+13, letter, ha='center', va='center', fontsize=9.5)
        ax.plot([21, 119], [baseline, baseline], color=MUTED, lw=.6)
        for x, fraction, color in zip(centers, FRACTIONS[row], [BLUE, ORANGE, GREEN]):
            ax.bar(x, 31*fraction, width=18, bottom=baseline,
                   color=color, edgecolor=color, linewidth=.6)
        # Both allocations enter the same aggregation; the mapping is many-to-one.
        ax.add_patch(FancyArrowPatch((122, baseline+12), (153, 57),
                                    arrowstyle='->', mutation_scale=8,
                                    linewidth=.8, color=MUTED,
                                    connectionstyle='arc3,rad=0'))
    for x, label in zip(centers, ['low', 'middle', 'high']):
        ax.text(x, 9, label, ha='center', va='center', fontsize=9.5)

    # The common time-dependent scale is shared by A and B.
    ax.plot([157, 157, 232], [83, 29, 29], color=MUTED, lw=.6)
    x = 160+69*t
    y = 43+23*(scale-scale.min())/(scale.max()-scale.min())
    ax.plot(x, y, color=INK, lw=1.2)
    ax.text(192, 79, r'$\sigma_t^{A}=\sigma_t^{B}$', ha='center', va='center', fontsize=10)
    ax.text(194, 15, r'$t$', ha='center', va='center', fontsize=9.5)

    out = Path(__file__).with_name('spectral_motivation')
    for extension in ['pdf', 'svg', 'png']:
        p = out.with_suffix('.'+extension)
        fig.savefig(p, dpi=600, facecolor='white')
        if extension == 'svg':
            p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__ == '__main__':
    main()
