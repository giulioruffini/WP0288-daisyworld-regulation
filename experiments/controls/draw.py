"""Draw the robustness figures from archived trial tables and population histories."""
from pathlib import Path
import argparse
import sys
import os
import tempfile
import numpy as np
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import PercentFormatter

HERE=Path(__file__).resolve().parent
DATA=HERE/"data"
NAVY,TEAL,RUST,STONE,PALE,BLUE="#142F42","#006E68","#AB421B","#475F71","#D9E5EB","#245D97"
DENSITY=LinearSegmentedColormap.from_list("density",["#FAFBFC","#BDDFDA","#65B6A9","#187D7D","#0C3F53","#101C35"])
GRID=LinearSegmentedColormap.from_list("grid",["#F3F7F9","#B0DECF","#40998D","#135F67","#152F42"])
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10.2,"axes.labelsize":10.2,
    "xtick.labelsize":9.2,"ytick.labelsize":9.2,"legend.fontsize":9.5,
    "axes.edgecolor":STONE,"axes.labelcolor":NAVY,"text.color":NAVY,"axes.titlecolor":NAVY,
    "xtick.color":STONE,"ytick.color":STONE,"axes.linewidth":.7,
    "axes.spines.right":False,"axes.spines.top":False,"axes.axisbelow":True,
    "legend.frameon":False,"lines.solid_capstyle":"round","pdf.fonttype":42,
    "savefig.facecolor":"white","mathtext.fontset":"dejavusans"})


def data(name):
    import pandas as pd
    return pd.read_csv(DATA/(name+".csv"))


def finish(f,key,args):
    args.out.mkdir(exist_ok=True,parents=True)
    f.canvas.draw()
    f.savefig(args.out/(key+".pdf"),dpi=450,metadata={"CreationDate":None,"ModDate":None})
    plt.close(f)


def title(ax,letter,label):
    ax.set_title(letter+"   "+label,loc="left",weight="bold",fontsize=10.4,pad=7)


def profiles(args):
    with np.load(DATA/"profiles.npz") as z:
        f=plt.figure(figsize=(6.3,4.32))
        for i,k in enumerate(("630_clip","630_reflect","504_clip","504_reflect")):
            j=i%2
            a=f.add_axes([.104+.449*j,.62-.351*(i//2),.409,.255])
            h=z[k]
            assert h.shape==(213,100) and (h.sum(1)==8000).all()
            m=a.imshow(h.T/80.,aspect="auto",origin="lower",extent=(-1.5,637.5,0,1),
                       interpolation="nearest",norm=PowerNorm(.5,vmin=0,vmax=12),cmap=DENSITY)
            for x in (138,498):a.axvline(x,lw=.8,ls=(0,(3,2)),color=STONE)
            a.set_xlim(-1.5,637.5)
            a.set(xticks=[0,138,318,498,636],yticks=[0,.5,1.])
            if j:a.tick_params(labelleft=False)
            if i<2:a.tick_params(labelbottom=False)
            title(a,"ABCD"[i],("±50%" if i<2 else "±40%")+(", clipping" if j==0 else ", reflection"))
        f.text(.013,.569,"Individual albedo",rotation=90,ha="left",va="center")
        f.text(.525,.147,"Time (daisy lifetimes)",ha="center")
        cb=f.colorbar(m,cax=f.add_axes([.55,.064,.39,.033]),orientation="horizontal",
                      ticks=[0,1,4,9,12],extend="max")
        cb.ax.tick_params(labelsize=9.1,pad=2)
        f.text(.104,.079,"Daisies per 0.01 albedo bin (%)",va="center",ha="left",size=9.4)
        finish(f,"limits",args)


def light_response(args):
    z=data("bounds").query("hi==1").copy()
    f=plt.figure(figsize=(6.3,2.52))
    axes=[f.add_axes([.08+.49*i,.243,.401,.59]) for i in range(2)]
    for mode,c,m,label in [("clip",TEAL,"o","Clipping"),("reflect",RUST,"s","Reflection")]:
        d=z[z["mode"]==mode]
        tab=d[d.strict==1].groupby("amplitude")
        for a,v in zip(axes,[tab.at_high.median()/80,tab.rapid.sum()]):
            a.plot(v.index/1.26*100,v,color=c,lw=1.5,marker=m,ms=5.2,mfc=c if mode=="clip" else "white",mew=1.25,label=label)
    title(axes[0],"A","Daisies at albedo 1 (%)")
    title(axes[1],"B","Rapid responses per 100")
    axes[0].set(ylim=(-.24,4.12),yticks=[0,1,2,3,4])
    axes[1].set(ylim=(-6,106),yticks=[0,25,50,75,100])
    for a in axes:
        a.set(xticks=[20,25,30,35,40,45,50],xlim=(19,51))
        a.grid(axis="y",lw=.6,color=PALE)
    axes[0].legend(loc="upper left",handlelength=1.4,borderaxespad=.12)
    f.text(.52,.025,"Amplitude of the light cycle (% of mean irradiance)",ha="center")
    finish(f,"amplitude",args)


def feedback(args):
    """Two copies have the same first action. Only one senses its climatic effect."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    import csv
    rows={}
    with (DATA/"consequence.csv").open() as stream:
        for record in csv.DictReader(stream):
            signal=record["signal"]
            key=(int(record["seed"]),signal)
            if key not in rows:
                rows[key]=np.full((2,11),np.nan)
            rows[key][(int(record["sign"])+1)//2,int(record["step"])]=float(record["T"])
    f=plt.figure(figsize=(6.3,4.52))
    top=f.add_axes([.012,.560,.98,.434])
    top.set(xlim=(0,100),ylim=(0,31))
    top.set(xticks=[],yticks=[])
    top.set_axis_off()
    top.text(0,30.7,"A   Temperature used for growth",weight="bold",size=10.4,va="top")
    def block(x,y,w,h,fill,c,first,second):
        top.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.1,rounding_size=1.",
                       facecolor=fill,edgecolor=c,lw=.8))
        top.text(x+w/2,y+h*.68,first,color=c,weight="bold",size=9.35,ha="center",va="center")
        top.text(x+w/2,y+h*.28,second,color=NAVY,size=10.,ha="center",va="center")
    block(.5,13.3,28.5,9.3,"#ECF7F2",TEAL,"Current albedo",r"$T_g=T_{\mathrm{eq}}(A_t,L)$")
    block(.5,.8,28.5,9.3,"#FFF4ED",RUST,"Initial albedo",r"$T_g=T_{\mathrm{eq}}(A_{\rm in},L)$")
    block(37.8,5.25,28.8,12.9,"#F3F7FA",NAVY,"Local growth",r"$\beta[T_g+q(A_t-a_i)]$")
    block(73.5,5.25,26,12.9,"#F3F7FA",NAVY,"Competition",r"New albedo $A_{t+1}$")
    def arrow(a,b,c,ls="-"):
        top.add_patch(FancyArrowPatch(a,b,shrinkA=0,shrinkB=0,arrowstyle="-|>",mutation_scale=9.6,
                                      lw=1.35,ls=ls,color=c))
    arrow((29.4,17.95),(37.4,13.8),TEAL)
    arrow((29.4,5.45),(37.4,9.6),RUST,(0,(3,1.3)))
    arrow((67.,11.7),(73.1,11.7),NAVY)
    top.plot([86.5,86.5,14.75,14.75],[18.4,25.1,25.1,24.6],c=TEAL,lw=1.25)
    arrow((14.75,25.1),(14.75,22.95),TEAL)
    top.text(65.,25.7,"The new albedo sets the next planetary temperature",
             ha="center",va="bottom",size=9.15,color=TEAL)
    axes=[f.add_axes([.123+.474*i,.175,.377,.299]) for i in range(2)]
    title(axes[0],"B","After dimming")
    title(axes[1],"C","Error across both trials")
    for key,c,mark,ls,label in [("held",RUST,"s","--","Initial albedo"),
                                ("return",BLUE,"^",(0,(1,1.3)),"Feedback restored after update 2"),
                                ("closed",TEAL,"o","-","Current albedo")]:
        d=np.asarray([u for (_,k),u in rows.items() if k==key])
        assert d.shape==(83,2,11) and np.isfinite(d).all()
        err=np.sqrt(np.mean((d-295.5)**2,axis=1))
        for ax,x in zip(axes,[d[:,0],err]):
            lo,mid,hi=np.percentile(x,[10,50,90],axis=0)
            ax.fill_between(np.arange(11),lo,hi,color=c,alpha=.12,lw=0)
            ax.plot(mid,marker=mark,color=c,ls=ls,ms=4.2,mfc=c if key=="closed" else "white",
                    label=label,lw=1.45)
    a,b=axes
    a.axhline(295.5,lw=.7,color=STONE,zorder=0)
    a.set(ylabel="Temperature (K)",yticks=[285,295.5,310,325,335],ylim=(281,338))
    a.set_yticklabels(["285","295.5","310","325","335"])
    b.set(ylim=(-2,48),ylabel="Error (K)",yticks=[0,10,20,30,40])
    for ax in axes:
        ax.set(xticks=[0,2,4,6,8,10],xlim=(-.28,10.28))
        ax.grid(axis="y",lw=.55,color=PALE)
    f.text(.53,.073,"Updates since the change in starlight",size=9.8,ha="center")
    handles,labels=a.get_legend_handles_labels()
    f.legend(*[[seq[i] for i in (2,0,1)] for seq in (handles,labels)],
             ncol=3,loc="lower center",bbox_to_anchor=(.5,.001),borderaxespad=0,
             handlelength=2.2,handletextpad=.45,columnspacing=1.45,fontsize=9.15)
    finish(f,"feedback",args)


PLOTS=[profiles,light_response,feedback]
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"figures")
    p.set_defaults(check=None)
    p.add_argument("names",nargs="*")
    aa=p.parse_args()
    for fn in PLOTS:
        if not aa.names or fn.__name__ in aa.names:
            fn(aa)
