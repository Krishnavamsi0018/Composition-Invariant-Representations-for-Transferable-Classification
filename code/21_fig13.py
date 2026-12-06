"""Paper 1 - figure 13: ComBat does not solve the deployment problem."""
import json, numpy as np, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
    "font.size":8,"axes.titlesize":9,"axes.labelsize":8,"xtick.labelsize":7,
    "ytick.labelsize":7,"legend.fontsize":7,"axes.linewidth":0.8,
    "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":300,
    "savefig.dpi":300,"savefig.bbox":"tight","axes.titleweight":"bold",
    "axes.titlelocation":"left"})
BLUE,ORANGE,GREEN,RED,PURPLE,GREY="#2C6E9B","#E1812C","#3A923A","#C03D3E","#7B6FB0","#8C8C8C"
C=json.load(open("work/combat.json"))
sw=C["composition_sweep"]; D=C["dependence"]
fig=plt.figure(figsize=(7.4,2.7))
gs=fig.add_gridspec(1,3,wspace=0.44,width_ratios=[1.25,1,1])

ax=fig.add_subplot(gs[0,0])
ax.text(-0.17,1.06,"a",transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom")
x=[r["frac"] for r in sw]
for key,c,nm in [("combat_sp",RED,"ComBat"),("n1_sp",ORANGE,"Cohort z-score"),
                 ("n2_sp",GREEN,"Within-sample rank")]:
    ax.plot(x,[r[key] for r in sw],"-o",ms=3.4,lw=1.4,c=c,label=nm)
cb=[r["combat_sp"] for r in sw]; sd=[r["combat_sp_sd"] for r in sw]
ax.fill_between(x,np.array(cb)-np.array(sd),np.array(cb)+np.array(sd),color=RED,alpha=0.15,lw=0)
ax.axvline(0.75,ls=":",lw=0.9,c="k")
ax.annotate("training\ncase mix",(0.75,1.06),fontsize=5.2,ha="center",va="top")
ax.set_xlabel("Tumour fraction of the submitted batch")
ax.set_ylabel("Specificity"); ax.set_ylim(0,1.12)
ax.set_title("Same specimens, different batch",fontsize=7.4)
ax.legend(frameon=False,fontsize=5.4,loc="lower right",handlelength=1.3)

ax=fig.add_subplot(gs[0,1])
ax.text(-0.17,1.06,"b",transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom")
ks=["ComBat","N1","N2"]; lbl=["ComBat","Cohort\nz-score","Within-sample\nrank"]
cols=[RED,ORANGE,GREEN]
sp=[D[k]["span"] for k in ks]
ax.bar(range(3),sp,color=cols,width=0.58)
for i,k in enumerate(ks):
    ax.text(i,sp[i]+0.025,f"{D[k]['lo']:.2f}\u2013{D[k]['hi']:.2f}",ha="center",fontsize=5.6,
            fontweight="bold")
ax.set_xticks(range(3)); ax.set_xticklabels(lbl,fontsize=5.6)
ax.set_ylabel("Specificity span across compositions"); ax.set_ylim(0,1.08)
ax.set_title("How far the operating point moves",fontsize=7.4)

ax=fig.add_subplot(gs[0,2])
ax.text(-0.17,1.06,"c",transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom")
R=C["retrospective"]; P=C["retrospective_pooled"]
coh=list(R)+["POOLED"]
cbv=[R[g]["sp"] for g in R]+[P["sp"]]
n1v=[R[g]["n1_sp"] for g in R]+[0.47]
n2v=[R[g]["n2_sp"] for g in R]+[0.84]
xx=np.arange(len(coh))
ax.bar(xx-0.26,cbv,width=0.25,color=RED,label="ComBat")
ax.bar(xx,n1v,width=0.25,color=ORANGE,label="Cohort z-score")
ax.bar(xx+0.26,n2v,width=0.25,color=GREEN,label="Within-sample rank")
ax.set_xticks(xx); ax.set_xticklabels([c.replace("GSE","") for c in coh],fontsize=5.4,
                                      rotation=25,ha="right")
ax.set_ylabel("External specificity"); ax.set_ylim(0,1.05)
ax.set_title("ComBat at its most favourable",fontsize=7.4)
ax.legend(frameon=False,fontsize=5.0,handlelength=1.0,loc="upper left")
fig.savefig("figs/fig13_combat.png",dpi=300,bbox_inches="tight",facecolor="white")
print("wrote figs/fig13_combat.png")
