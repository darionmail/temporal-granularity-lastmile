"""Figure 4 (algorithms-4734969, R1 v2). Usage: python figure4.py [figure4_input_daylevel.csv] [output.png]
Plots design means over depot-days of day-level values (see README)."""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
IN=sys.argv[1] if len(sys.argv)>1 else 'figure4_input_daylevel.csv'
OUT=sys.argv[2] if len(sys.argv)>2 else 'Figure4_reproduced.png'
D=pd.read_csv(IN)
g=D.groupby('design'); M=pd.DataFrame({'cont':g.cont.mean()*100,'ridx':g.ridx.mean(),'tb3':g.tb3.mean()*100})
gd=D.groupby(['design','depot']); Md=pd.DataFrame({'cont':gd.cont.mean()*100,'ridx':gd.ridx.mean(),'tb3':gd.tb3.mean()*100}).reset_index()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
C={'FIX':'#2878d6','PEN':'#ee6a3c','DWS':'#17a77a','DCS':'#f0a30a'}
fig,ax=plt.subplots(1,2,figsize=(11.1,5.2),dpi=200)
lams=[0,250,500,1000,2000,5000]; ps=[f'PEN-S{l}' for l in lams]
off={0:(-36,-6),250:(-30,5),500:(-30,6),1000:(-20,6),2000:(6,-4),5000:(6,-4)}
for i,(a,col,ttl,yl) in enumerate([(ax[0],'ridx','(a) Road travel incl. depot drives','Road travel, fixed plan = 100'),(ax[1],'tb3','(b) Balance of modelled working time','Districts within ±14% of daily mean\nworking time (%), 3 min per parcel')]):
    for des,mk,cc in [('PEN-S1000','o',C['PEN']),('DWS-HS','^',C['DWS'])]:
        x=Md[Md.design==des]; a.scatter(x.cont,x[col],s=22,marker=mk,color=cc,alpha=0.35,lw=0,zorder=1)
    a.plot(M.loc[ps,'cont'],M.loc[ps,col],'-',color=C['PEN'],lw=1.5,zorder=2)
    a.scatter(M.loc[ps,'cont'],M.loc[ps,col],s=60,color=C['PEN'],zorder=3,label='Minimal-change rebalancing with minimal hotspot splitting (λ = 0–5 km)')
    if i==0:
        for l,p in zip(lams,ps):
            a.annotate(f'λ={l/1000:g}' if l==0 else f'{l/1000:g}',(M.loc[p,'cont'],M.loc[p,col]),xytext=off[l],textcoords='offset points',fontsize=8.5,color='#a03a10')
    a.scatter(M.loc['PEN','cont'],M.loc['PEN',col],s=60,facecolor='white',edgecolor=C['PEN'],lw=1.6,zorder=4,label='Minimal-change rebalancing, original (λ = 1 km)')
    a.scatter(M.loc['DWS-HS','cont'],M.loc['DWS-HS',col],s=80,marker='^',color=C['DWS'],zorder=3,label='Daily re-optimisation, warm start, hard band with minimal hotspot splitting')
    a.scatter(M.loc['DWS','cont'],M.loc['DWS',col],s=70,marker='^',facecolor='white',edgecolor=C['DWS'],lw=1.6,zorder=3,label='Daily re-optimisation, warm start, original')
    a.scatter(M.loc['DCS-H','cont'],M.loc['DCS-H',col],s=80,marker='v',color=C['DCS'],zorder=3,label='Daily re-optimisation, cold start, hard band')
    a.scatter(M.loc['FIX','cont'],M.loc['FIX',col],s=70,marker='s',color=C['FIX'],zorder=3,label='Fixed monthly plan')
    a.set_title(ttl,loc='left'); a.set_xlabel('Territory continuity (%)'); a.set_ylabel(yl)
    a.grid(color='#e6e6e6'); a.spines[['top','right']].set_visible(False); a.set_xlim(58,102)
ax[0].set_ylim(98.5,107.5); ax[1].set_ylim(30,100)
h,l=ax[0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=2,frameon=False,fontsize=9.5,bbox_to_anchor=(0.5,0.0))
fig.text(0.5,-0.015,'Mean of four depots, 916 depot-days; numbers next to the curve in (a): λ in km. Small markers: single depots (λ = 1 km and daily re-optimisation, both with minimal hotspot splitting).',ha='center',fontsize=8.5,color='#555555')
fig.tight_layout(rect=(0,0.17,1,1)); fig.savefig(OUT,dpi=200,bbox_inches='tight')
# exact plotted values (unrounded)
keep=['FIX','PEN','DWS','DWS-H','DCS-H','DWS-HS']+ps
M.loc[keep].rename(columns={'cont':'continuity_pct','ridx':'road_travel_index_FIX100','tb3':'working_time_in_band_pct_3min'}).to_csv('figure4_plotted_means.csv',float_format='%.6f')
Md[Md.design.isin(['PEN-S1000','DWS-HS'])].rename(columns={'cont':'continuity_pct','ridx':'road_travel_index_FIX100','tb3':'working_time_in_band_pct_3min'}).to_csv('figure4_plotted_depot_points.csv',index=False,float_format='%.6f')
