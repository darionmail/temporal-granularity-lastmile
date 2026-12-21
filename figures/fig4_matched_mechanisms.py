"""Reconstruct the R1 matched-mechanisms figure from final supplementary tables S2/S3.
Usage: python figure4_R1_600dpi.py /path/to/supplementary_directory
Input: published values rounded to one decimal place; no private data required.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

p=argparse.ArgumentParser()
p.add_argument('data',type=Path)
p.add_argument('--output',type=Path,default=Path('Figure_4.png'))
args=p.parse_args()
s2=pd.read_csv(args.data/'Data_Supplementary_Table_S2_Matched_mechanisms_by_depot.csv')
s3=pd.read_csv(args.data/'Data_Supplementary_Table_S3_Working_time_balance_by_depot.csv')
df=s2.merge(s3[s3.service_min_per_parcel_scenario==3],on=['depot','design'],validate='one_to_one')
assert len(df)==70 and set(df.depot)=={'All depots','Depot01','Depot02','Depot03','Depot04'}
pool=df.set_index(['depot','design'])
lams=['0','0.25','0.5','1','2','5']
pen=[f'PEN-S (lambda={v} km)' for v in lams]
orange='#ed693d'; green='#17a57d'; yellow='#efa500'; blue='#2878cf'
styles={'PEN (lambda=1 km)':(orange,'o',False),
        'DWS-HS':(green,'^',True),'DWS':(green,'^',False),
        'DCS-H':(yellow,'v',True),'FIX':(blue,'s',True)}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                     'axes.labelsize':12,'axes.titlesize':14,
                     'xtick.labelsize':11,'ytick.labelsize':11,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.facecolor':'white'})
fig,axs=plt.subplots(1,2,figsize=(11.055,5.34),dpi=600)
fig.subplots_adjust(left=.066,right=.989,top=.941,bottom=.32,wspace=.205)
for ax,ykey in zip(axs,['travel_index_FIX100','in_band_working_time_pct']):
    ax.set_axisbelow(True)
    ax.grid(color='#e0e0e0',linewidth=.8)
    ax.set_xlim(57,102); ax.set_xticks(range(60,101,5))
    ax.set_xlabel('Territory continuity (%)')
    for design,color,marker in [(pen[3],orange,'o'),('DWS-HS',green,'^')]:
        pts=df[(df.design==design)&(df.depot!='All depots')]
        ax.scatter(pts.continuity_pct,pts[ykey],marker=marker,s=20,color=color,alpha=.36,linewidths=0,zorder=2)
    d=pool.loc['All depots'].loc[pen]
    if ax is axs[0]:
        ax.plot(d.continuity_pct,d[ykey],color=orange,linewidth=1.6,zorder=3)
    ax.scatter(d.continuity_pct,d[ykey],color=orange,s=82,marker='o',zorder=4,linewidths=0)
    for design,(color,marker,filled) in styles.items():
        row=pool.loc[('All depots',design)]
        ax.scatter(row.continuity_pct,row[ykey],marker=marker,s=86 if marker!='s' else 82,
                   facecolors=color if filled else 'none',edgecolors=color,
                   linewidths=1.5,zorder=5)
axs[0].set_title('(a) Road travel incl. depot drives',loc='left',pad=5)
axs[0].set_ylabel('Road travel, fixed plan = 100')
axs[0].set_ylim(98.5,107.55); axs[0].set_yticks(range(99,108))
axs[1].set_title('(b) Balance of modelled working time',loc='left',pad=5)
axs[1].set_ylabel('Districts within ±14% of daily mean\nworking time (%), 3 min per parcel')
axs[1].set_ylim(30,100); axs[1].set_yticks(range(30,101,10))
offsets=[(-20,-2),(-21,7),(-23,9),(-18,10),(10,-1),(10,-1)]
for v,design,offset in zip(lams,pen,offsets):
    row=pool.loc[('All depots',design)]
    axs[0].annotate('λ=0' if v=='0' else v,(row.continuity_pct,row.travel_index_FIX100),
                    xytext=offset,textcoords='offset points',ha='right' if offset[0]<0 else 'left',
                    va='center',color='#aa3917',fontsize=9)
def legend(marker,color,filled,label):
    return Line2D([0],[0],marker=marker,markersize=9,linestyle='none',markerfacecolor=color if filled else 'none',markeredgecolor=color,markeredgewidth=1.5,label=label)
handles=[
legend('o',orange,True,'Minimal-change rebalancing with minimal hotspot splitting (λ = 0–5 km)'),
legend('o',orange,False,'Minimal-change rebalancing, original (λ = 1 km)'),
legend('^',green,True,'Daily re-optimisation, warm start, hard band with minimal hotspot splitting'),
legend('^',green,False,'Daily re-optimisation, warm start, original'),
legend('v',yellow,True,'Daily re-optimisation, cold start, hard band'),
legend('s',blue,True,'Fixed monthly plan')]
fig.legend(handles=handles,ncol=2,loc='lower center',bbox_to_anchor=(.5,.058),
           fontsize=9.4,frameon=False,columnspacing=1.55,handletextpad=.7,labelspacing=.50)
fig.text(.5,.015,'Mean of four depots, 916 depot-days; numbers next to the curve in (a): λ in km. Small markers: single depots (λ = 1 km and daily re-optimisation, both with minimal hotspot splitting).',
         ha='center',va='bottom',fontsize=8.1,color='#555555')
fig.savefig(args.output,dpi=600)
