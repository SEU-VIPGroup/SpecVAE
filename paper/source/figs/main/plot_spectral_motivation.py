"""Figure 1: equal pointwise uncertainty with different spectral allocations.

Independent Gaussian sine/cosine coefficients define each band's trajectories.
The squared sine/cosine pair sums to one, so marginal band variance is exactly
its allocation fraction times scale(t)^2. Both cases therefore have the same
mean and pointwise 95% Gaussian interval. The fractions are defined examples,
not dataset measurements or model predictions.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica'],
    'font.size': 9.5, 'text.usetex': True,
    'text.latex.preamble': (
        r'\usepackage{fix-cm}\usepackage[T1]{fontenc}'
        r'\usepackage{newtxtext}\usepackage{amsmath}'
    ),
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
})
BLUE, ORANGE, GREEN, PURPLE = '#80AED3', '#FFB37D', '#91C185', '#BAA5D4'
INK, MUTED = '#2B2F34', '#59616B'
FRACTIONS = np.array([[.75, .15, .10], [.10, .15, .75]])


def main():
    t = np.linspace(0, 1, 420)
    scale = .7 + .15*np.sin(np.pi*t)
    mean = .5*np.sin(2*np.pi*(.7*t-.1)) + .25*t
    frequencies = np.array([.7, 2.8, 10.0])
    basis = np.stack([np.cos(2*np.pi*frequencies[:, None]*t),
                      np.sin(2*np.pi*frequencies[:, None]*t)], axis=-1)
    assert np.allclose((basis**2).sum(axis=-1), 1)
    band_variances = FRACTIONS[:, :, None] * scale[None, None, :]**2
    assert np.allclose(band_variances.sum(axis=1), scale**2)
    coefficients = np.random.default_rng(18).normal(size=(3, 3, 2))
    samples = mean[None, None, :] + scale[None, None, :] * np.einsum(
        'cb,sbd,btd->cst', np.sqrt(FRACTIONS), coefficients, basis)

    fig = plt.figure(figsize=(3.3125, 1.80))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 238.5), ylim=(0, 129.6)); ax.axis('off')
    ax.text(119.25, 122.5, r'\textbf{Same mean and 95\% interval}',
            ha='center', va='center', fontsize=9.5)
    for case, (left, color, label) in enumerate([
        (8, BLUE, r'A: Slow variation'),
        (128, GREEN, r'B: Rapid variation'),
    ]):
        ax.text(left+51, 108, label, ha='center', va='center', fontsize=9.5)
        x = left+102*t
        transform = lambda y: 78 + 7.6*y
        ax.fill_between(x, transform(mean-1.96*scale), transform(mean+1.96*scale),
                        facecolor=PURPLE, alpha=.24, edgecolor='none')
        # Identical outlines make the common marginal interval explicit.
        for sign in [-1, 1]:
            ax.plot(x, transform(mean+sign*1.96*scale), color=PURPLE, lw=.55)
        for trajectory in samples[case]:
            ax.plot(x, transform(trajectory), color=color, lw=.8, alpha=.95)
        ax.plot(x, transform(mean), color=INK, lw=.8, dashes=(3,2))

    ax.text(119.25, 48, r'\textbf{Different band variances}',
            ha='center', va='center', fontsize=9.5)
    for case, left in enumerate([8,128]):
        centers = left + np.array([17,51,85])
        ax.plot([left+4,left+98],[17,17],color=MUTED,lw=.6)
        for x, fraction, color in zip(centers,FRACTIONS[case],[BLUE,ORANGE,GREEN]):
            ax.bar(x,30*fraction,width=18,bottom=17,color=color,edgecolor=color,lw=.5)
        for x,label in zip(centers,['low','middle','high']):
            ax.text(x,7,label,ha='center',va='center',fontsize=9.5)
    out = Path(__file__).with_name('spectral_motivation')
    for extension in ['pdf','svg','png']:
        p=out.with_suffix('.'+extension)
        fig.savefig(p,dpi=600,facecolor='white')
        if extension=='svg':
            p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
    plt.close(fig)

if __name__=='__main__':
    main()
