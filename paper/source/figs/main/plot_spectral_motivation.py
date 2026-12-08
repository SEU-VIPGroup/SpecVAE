"""Figure 1 at its final single-column size; all ordinary labels are >=9pt."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica'],
 'font.size':9.5,'text.usetex':True,
 'text.latex.preamble':r'\usepackage{fix-cm}\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{amsmath}',
 'pdf.fonttype':42,'svg.fonttype':'none'})
BLUE,ORANGE,GREEN,PURPLE,RED='#80AED3','#FFB37D','#91C185','#BAA5D4','#EA5D54'
INK='#2B2F34';MUTED='#59616B'

def arrow(ax,a,b,c):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=7,linewidth=.7,color=c))

def frame(ax,title):
 ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 ax.add_patch(FancyBboxPatch((.008,.015),.984,.97,boxstyle='round,pad=0,rounding_size=.025',
  fc='white',ec=MUTED,lw=.6))
 ax.axhspan(.81,.98,xmin=.015,xmax=.985,color='#E8F0F6',zorder=0)
 ax.text(.5,.9,title,ha='center',va='center',fontsize=9.5)

def main():
 t=np.linspace(0,1,220)
 low=.62*np.sin(2*np.pi*(1.35*t+.04))
 middle=.18*np.sin(2*np.pi*(4*t+.15))
 high=.16*np.sin(2*np.pi*(17*t+.12))
 observed=low+middle+high
 fig,axes=plt.subplots(1,2,figsize=(3.3125,1.50),gridspec_kw={'wspace':.055})
 fig.subplots_adjust(left=.004,right=.996,top=.996,bottom=.004)
 ax=axes[0];frame(ax,r'\textbf{Temporal scale} $\sigma_t$')
 ax.text(.08,.715,'Mixed signal',fontsize=9.5,ha='left',color=MUTED)
 x=.07+.52*t;y=.44+.16*low/max(abs(low));obs=.44+.16*observed/max(abs(observed))
 ax.fill_between(x,y-.12,y+.12,color=RED,alpha=.25,lw=0)
 ax.plot(x,obs,color=INK,lw=.6,alpha=.7);ax.plot(x,y,color=RED,lw=.9)
 ax.plot([.06,.06,.60],[.65,.22,.22],color=MUTED,lw=.6)
 ax.text(.30,.13,r'$t$',ha='center',fontsize=9.5)
 for cy,c in zip([.59,.44,.29],[BLUE,ORANGE,GREEN]):arrow(ax,(.62,cy),(.78,.44),c)
 ax.add_patch(FancyBboxPatch((.78,.35),.18,.18,boxstyle='round,pad=.005,rounding_size=.02',fc='#E5DEEE',ec=PURPLE,lw=.7))
 ax.text(.87,.44,r'$\sigma_t$',ha='center',va='center',fontsize=10)
 ax.text(.76,.13,'Aggregate',ha='center',fontsize=9.5,color=MUTED)
 ax=axes[1];frame(ax,r'\textbf{Spectral scales} $\sigma(f,t)$')
 for b,(label,c,cy,sig,width) in enumerate(zip(['low','middle','high'],[BLUE,ORANGE,GREEN],[.68,.46,.24],[low,middle,high],[.018,.032,.05]),1):
  ax.text(.035,cy,label,ha='left',va='center',fontsize=9.5)
  x=.34+.31*t;y=cy+.045*sig/max(abs(sig))
  ax.fill_between(x,y-width,y+width,color=c,alpha=.4,lw=0);ax.plot(x,y,color=c,lw=.9)
  arrow(ax,(.66,cy),(.77,cy),c)
  ax.add_patch(FancyBboxPatch((.78,cy-.075),.18,.15,boxstyle='round,pad=.005,rounding_size=.015',fc=c,alpha=.42,ec=c,lw=.7))
  ax.text(.87,cy,rf'$\sigma_t^{{({b})}}$',ha='center',va='center',fontsize=10)
 ax.text(.49,.08,r'$t$',ha='center',fontsize=9.5)
 out=Path(__file__).with_name('spectral_motivation')
 for ext in ['pdf','svg','png']:fig.savefig(out.with_suffix('.'+ext),dpi=600,facecolor='white')
 plt.close(fig)
if __name__=='__main__':main()
