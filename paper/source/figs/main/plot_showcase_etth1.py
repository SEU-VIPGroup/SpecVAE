"""Redraw the existing ETTh1 window from saved data, without model inference."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica'],
 'font.size':9.4,'axes.labelsize':9.4,'xtick.labelsize':9.4,'ytick.labelsize':9.4,
 'axes.titlesize':10,'legend.fontsize':9.4,'pdf.fonttype':42,'svg.fonttype':'none'})

def main():
 root=Path(__file__).parent;a=json.loads((root/'showcase_etth1_data.json').read_text())
 fig,axes=plt.subplots(1,3,figsize=(7,1.90),sharey=True)
 fig.subplots_adjust(left=.07,right=.995,bottom=.22,top=.78,wspace=.15)
 colors=['#80AED3','#91C185','#BAA5D4']
 lo=min(min(p[k]) for p in a['panels'] for k in ['past','truth','mean','lower','upper'])
 hi=max(max(p[k]) for p in a['panels'] for k in ['past','truth','mean','lower','upper'])
 pad=.08*(hi-lo)
 for ax,p,c in zip(axes,a['panels'],colors):
  xp=np.arange(168);xf=np.arange(168,360)
  ax.plot(xp,p['past'],color='#666666',lw=.65)
  ax.plot(xf,p['truth'],color='#202124',lw=.7)
  ax.fill_between(xf,p['lower'],p['upper'],color=c,alpha=.5,lw=0)
  ax.plot(xf,p['mean'],color={'SpecVAE':'#28628F','NsDiff':'#43733A','TMDM':'#735795'}[p['model']],lw=.8)
  ax.axvline(167.5,color='#737B85',ls='--',lw=.6)
  ax.set_title(p['model'],weight='bold',color='#222222',pad=3)
  ax.set_ylim(lo-pad,hi+pad);ax.set_xlim(0,359);ax.set_xticks([0,100,200,300]);ax.set_yticks([-6,-4,-2,0,2])
  ax.set_xlabel('Time step',labelpad=2);ax.tick_params(length=2,pad=2)
  ax.grid(True,color='#DCE0E4',lw=.45)
  ax.spines[['top','right']].set_visible(False)
 axes[0].set_ylabel('ETTh1',labelpad=2)
 handles=[Line2D([],[],color='#666666',lw=.7),Line2D([],[],color='#202124',lw=.8),Patch(fc=colors[0],alpha=.5),Line2D([],[],color='#28628F',lw=.9)]
 fig.legend(handles,['Context','Ground truth','95% PI','Mean'],ncol=4,loc='upper center',bbox_to_anchor=(.5,1.015),frameon=False,handlelength=1.6,columnspacing=1.8)
 for ext in ['pdf','svg','png']:fig.savefig(root/('showcase_etth1.'+ext),dpi=600,facecolor='white')
 plt.close(fig)
if __name__=='__main__':main()
