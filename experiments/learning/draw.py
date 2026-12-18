"""Plot repeated tests on copies of the populations used in WP0288."""
import argparse
from pathlib import Path
import sys

import numpy as np

from check import HERE, PROJECT, complete_cohort, read

sys.path.insert(0,str(PROJECT/"src/daisyworld"))
import figures as paper
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK, TEAL, RUST, BLUE, GRID, STEEL = (paper.INK, paper.TEAL, paper.RUST,
                                     paper.BLUE, paper.GRID, paper.STEEL)
plt = paper.plt
OLD_DATES = (0,138,498,636)


def series(ax, g, key, color, *, dashed=False):
    """Dots mark measurements. Lines connect adjacent dates without smoothing."""
    table = g.groupby("lifetime")[key].quantile([.1,.5,.9]).unstack()
    assert len(table)==63
    xs = table.index.to_numpy()
    ax.fill_between(xs,table[.1],table[.9],color=color,lw=0,alpha=.16)
    ax.plot(xs,table[.5],color=color,lw=1.35 if dashed else 1.65,
            ls=(0,(4,2)) if dashed else "-",zorder=4)
    if not dashed:
        ax.plot(xs,table[.5],"o",ms=2.1,color=color,mew=0,zorder=5,clip_on=False)
        ax.plot(OLD_DATES,table.loc[list(OLD_DATES),.5],"o",mec=color,mew=1.35,
                ms=4.8,mfc="white",zorder=6,clip_on=False)


def keyline(color,label,*,dashes=False,marker=None):
    return Line2D([],[],c=color,ls=(0,(4,2)) if dashes else "-",lw=1.65,label=label,
                  marker=marker,ms=4.4,mew=.7)


def history(data):
    cohort = complete_cohort(read(data/"course.csv.gz"))
    f = plt.figure(figsize=(6.1,4.52))
    prior = cohort[cohort.arm=="cycles"]
    controls = cohort[cohort.arm=="control"]
    f.legend(handles=[keyline(TEAL,"Exposed to cycles"),keyline(RUST,"Control without cycles",dashes=True)],
             loc="upper center",bbox_to_anchor=(.53,.999),ncol=2,handlelength=2.4,
             handletextpad=.7,borderaxespad=.12,columnspacing=2.1,fontsize=9.3)
    left, width = .109, .86
    for letter, key, bottom, height, maximum, title in (
            ("A","step9",.562,.276,10,"After a change in light"),
            ("B","steady9",.145,.262,7.15,"At unchanged light")):
        ax = f.add_axes([left,bottom,width,height])
        ax.set(xlim=(0,636),ylim=(-.12,maximum),xticks=[0,138,318,498,636],
               yticks=np.arange(0,maximum+.01,2),ylabel="RMS error (K)")
        ax.grid(axis="y",color=GRID,lw=.5)
        for t in (138,498):
            ax.axvline(t,c=STEEL,lw=.8,ls=(0,(2.5,2)),zorder=1)
        if letter=="B":
            ax.set_xlabel("Time (daisy lifetimes)",labelpad=4)
        else:
            ax.tick_params(axis="x",labelbottom=False,bottom=False)
        f.text(.012,bottom+height+.042,letter,va="center",size=11,weight="bold")
        f.text(left,bottom+height+.042,title,va="center",size=9.8,weight="bold")
        series(ax,controls,key,RUST,dashed=True)
        series(ax,prior,key,TEAL)
    for start, end, label in ((0,138,"Cycles"),(138,498,"Steady irradiance"),(498,636,"Replay")):
        x = left+width*start/636
        dx = width*(end-start)/636
        f.add_artist(Rectangle((x,.491),dx,.052,transform=f.transFigure,lw=0,
                               fc="#E5F3F0" if start!=138 else "#EDF1F5"))
        f.text(x+dx/2,.517,label,ha="center",va="center",fontsize=9.0,color=INK)
    return f


def deadlines(data):
    raw = read(data/"matched.csv.gz")
    raw = raw[raw.seed>=107]
    valid = raw.groupby("seed").prep.transform("min")==3
    df = raw[valid]
    assert len(df)==851*2
    f = plt.figure(figsize=(6.1,2.93))
    a = f.add_axes([.103,.195,.395,.544])
    b = f.add_axes([.637,.195,.350,.544])
    for letter, x, left, title in (("A",.010,.103,"After a change in light"),
                                   ("B",.519,.637,"After nine updates")):
        f.text(x,.821,letter,va="center",weight="bold",size=11)
        f.text(left,.821,title,va="center",weight="bold",size=9.7)
    a.set(xlim=(-.18,9.18),xticks=range(10),ylim=(-.15,10.15),yticks=np.arange(0,11,2),
          ylabel="RMS error (K)",xlabel="Completed updates")
    b.set(xlim=(-.55,2.55),xticks=[0,1,2],xticklabels=["Dimmer","Same","Brighter"],
          ylim=(-3.05,.32),yticks=[-3,-2,-1,0],ylabel="Mean offset (K)")
    for ax in (a,b):
        ax.grid(axis="y",lw=.55,color=GRID)
        ax.tick_params(pad=3.0)
    b.axhline(0,color=STEEL,lw=.95,ls=(0,(3,1.8)),zorder=1)
    b.set_xlabel("Light during the test")
    keys = []
    for lifetime, color, shift, shape in ((78,BLUE,-.115,"o"),(138,RUST,.115,"s")):
        early = lifetime==78
        label = "After 26 cycles" if early else "After 46 cycles"
        keys.append(keyline(color,label,dashes=not early,marker=shape))
        group = df[df.lifetime==lifetime]
        curves = group[[f"step{i}" for i in range(10)]].quantile([.1,.5,.9]).to_numpy()
        a.fill_between(range(10),curves[0],curves[2],lw=0,color=color,alpha=.15)
        a.plot(range(10),curves[1],lw=1.55,ls="-" if early else (0,(4,2)),
               marker=shape,ms=3.9 if early else 3.6,mew=.5,mec="white",c=color)
        bias = group[["dim_bias","steady_bias","bright_bias"]].quantile([.1,.5,.9]).to_numpy()
        b.errorbar(np.arange(3)+shift,bias[1],yerr=[bias[1]-bias[0],bias[2]-bias[1]],
                   color=color,lw=1.35,capsize=2.5,capthick=1.1,fmt=shape,ms=4.9,mew=.85)
    f.legend(handles=keys,loc="upper center",bbox_to_anchor=(.53,1.005),ncol=2,
             handlelength=2.5,borderaxespad=.12,columnspacing=2.4,fontsize=9.3)
    return f


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("--out",type=Path,default=HERE/"output/pdf")
    p.add_argument("--preview",type=Path)
    p.set_defaults(check=None)
    args = p.parse_args()
    for name,build in (("history",history),("deadlines",deadlines)):
        paper.save(build(args.data),name,args)
