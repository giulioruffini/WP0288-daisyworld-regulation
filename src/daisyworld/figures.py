"""Draw the manuscript figures from the primary histories and the separate period survey."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from binary import BAND, HIGH, LOW, classes, load_csv, temperature
from regulator import diagram
from switch import HERE, N, D, PERIOD, OPT, TOPT, L0, AMP, illustrative_history

INK, BLUE, RUST, TEAL = "#172F42", "#275994", "#B24B21", "#05766F"
GOLD, GRID, PALE, STEEL = "#A06C11", "#D7E0E6", "#DDF0E9", "#627887"
mpl.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":9.5, "axes.labelsize":9.5,
    "xtick.labelsize":8.7,"ytick.labelsize":8.7, "legend.fontsize":8.7,
    "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
    "axes.edgecolor":STEEL,"axes.linewidth":.75,"xtick.major.size":3,
    "ytick.major.size":3,"xtick.major.width":.65,"ytick.major.width":.65,
    "axes.spines.right":False,"axes.spines.top":False,
    "legend.frameon":False,"axes.axisbelow":True, "lines.solid_capstyle":"round",
    "pdf.fonttype":42,"ps.fonttype":42,"pdf.compression":9,
    "savefig.facecolor":"white", "axes.unicode_minus":True,
    "figure.dpi":125, "mathtext.fontset":"dejavusans",
})
MAIN="gradual_7_"


def panel(fig,x,y,letter):
    fig.text(x,y,letter,ha="left",va="top",size=11,weight="bold",color=INK)


def save(fig, name, args):
    args.out.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.out/(name+".pdf"),dpi=450,metadata={"CreationDate":None,"ModDate":None})
    if args.preview:
        args.preview.mkdir(exist_ok=True,parents=True)
        fig.savefig(args.preview/(name+".png"),dpi=151)
    plt.close(fig)


def foundation(args):
    # A and B use the paired histories. C has its own mean and fractional swing.
    mean, swing = 1.05, .40
    start,hold,again=illustrative_history(seed=7, mean=mean, swing=swing)
    assert np.array_equal(start[-1],hold[0]) and np.array_equal(hold[-1],again[0])
    draws=np.vstack((start,hold[1:],again[1:])).T/N*100
    assert draws.shape==(100,213)
    status=load_csv(args.data/"status.csv")
    f=plt.figure(figsize=(6.1,4.76))
    a=f.add_axes([.117,.642,.333,.261])
    b=f.add_axes([.617,.642,.342,.261])
    panel(f,.011,.936,"A")
    panel(f,.503,.936,"B")
    # Each record in the heat map spans one irradiance cycle.
    updates_per_lifetime=N/D
    cycle=PERIOD/updates_per_lifetime
    x=np.arange(len(start))
    assert (len(start),len(hold),len(again))==(47,121,47)
    end=(len(start)-1)*cycle
    replay=end+(len(hold)-1)*cycle
    last=replay+(len(again)-1)*cycle
    for h,label,delay,c,ls in (("gradual","Gradual",0,TEAL,"-"),("late","Delayed",14,RUST,"--")):
        amp=AMP*np.clip((x-delay)/(28-delay),0,1)
        a.plot(x*cycle,amp/L0*100,c=c,lw=1.8,ls=ls,label=label)
        steps=np.array([int(r["steps"]) for r in status if r["history"]==h])
        grid=np.arange((len(start)-1)*PERIOD+1)
        count=np.sum(steps[:,None]>=grid,axis=0)
        b.step(grid/updates_per_lifetime,count,where="post",c=c,lw=1.8,ls=ls)
        b.annotate(str(count[-1]),(end,count[-1]),xytext=(4,0),textcoords="offset points",
                   ha="left",va="center",color=c,size=8.5,weight="bold")
    for ax in (a,b):
        ax.set(xlim=(0,end),xticks=[0,14*cycle,28*cycle,end])
        ax.axvspan(28*cycle,end,color="#EDF2F5",zorder=-2)
        ax.grid(axis="y",lw=.48,color=GRID)
    a.set(ylim=(-1.5,54),yticks=[0,25,50],ylabel="Swing (% of mean)")
    b.set(ylim=(0,105),yticks=[0,25,50,75,100],ylabel="Still reproducing")
    f.text(.117,.972,f"Mean relative irradiance {L0:.2f}",va="center",size=9.0,weight="bold")
    f.legend(*a.get_legend_handles_labels(),loc="upper center",ncol=2,
             bbox_to_anchor=(.692,1.006),columnspacing=2.3,handlelength=2.4)
    panel(f,.011,.546,"C")
    f.text(.117,.53,f"Mean relative irradiance {mean:.2f}",va="center",size=9.0,weight="bold")
    f.text(.692,.53,f"Gradual increase to ±{swing:.0%} of mean",ha="center",va="center",size=8.7)
    c=f.add_axes([.117,.119,.772,.332])
    cmap=LinearSegmentedColormap.from_list("density",["#FAFBFC","#BDDFDA","#65B6A9","#187D7D","#0C3F53","#101C35"])
    cmap.set_over("#101C35")
    im=c.imshow(draws, origin="lower",extent=(-cycle/2,last+cycle/2,0,1),aspect="auto",cmap=cmap,
                norm=PowerNorm(.5,vmin=0,vmax=12),interpolation="nearest")
    for t in (end,replay):
        c.axvline(t,c=STEEL,lw=.8,ls=(0,(3,2)))
    for t,label in ((end/2,"Initial cycles"),((end+replay)/2,"Steady irradiance"),((replay+last)/2,"Replay")):
        c.text(t,1.052,label,ha="center",va="bottom",fontsize=9.0)
    c.set(xlim=(0,last),xticks=[0,end,replay,last],
          xlabel="Time (daisy lifetimes)",ylabel="Individual albedo",yticks=[0,.25,.5,.75,1])
    cb=f.colorbar(im,cax=f.add_axes([.914,.119,.017,.332]),extend="max",ticks=[0,1,4,9,12])
    cb.ax.set_title("%",fontsize=8.7,pad=5)
    cb.ax.tick_params(labelsize=8.4,pad=2)
    save(f,"evolution",args)


def separation(args):
    # All the original observations are retained. The denser set is verified
    # against the original tables by experiments/controls/samples.py.
    with np.load(HERE/"inputs/figure_samples.npz") as samples:
        t=samples["time"]/10
        splits=samples["two_peaks"]
        alive=samples["retained"]
        factors=100*samples["separation"]
        short=samples["one"]
        long=samples["eighteen"]
    f=plt.figure(figsize=(6.1,3.10))
    a=f.add_axes([.112,.232,.371,.584])
    b=f.add_axes([.602,.232,.371,.584])
    panel(f,.01,.986,"A")
    panel(f,.506,.986,"B")
    for y,label,c,marker,ls in ((splits,"Two peaks",BLUE,"o","-"),
                                (alive,"Survival",RUST,"s","--")):
        a.plot(t,y,ls,c=c,lw=1.35,marker=marker,markevery=[0,*range(3,len(t))],ms=3.1,
               mec=c,mew=.86,mfc="white" if y is splits else c,label=label)
    a.set(xlim=(-4,184),xticks=[0,60,120,180],
          xlabel="Lifetimes at steady irradiance",ylabel="Populations")
    for y,label,c,m,ls in ((short,"1 cycle",TEAL,"o","-"),(long,"18 cycles",RUST,"s","--")):
        b.plot(factors,y,c=c,lw=1.35,ls=ls,marker=m,ms=3.45,mec=c,
               mew=.9,mfc="white" if y is short else c,label=label)
    b.set(xlim=(-3,103),xticks=[0,25,50,75,100],xlabel="Shade separation retained (%)")
    for ax in (a,b):
        ax.set(ylim=(-5,114),yticks=[0,27,54,81,108])
        ax.grid(axis="y",color=GRID,lw=.5)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=2,borderaxespad=0,
                  columnspacing=1.0,handlelength=1.65,handletextpad=.45)
    save(f,"separation",args)


def growth(args):
    with np.load(args.stats/"profiles.npz") as profiles:
        grid=profiles["grid"]
        values=profiles["values"]
        names=list(profiles["windows"])
    assert values.shape==(108,3,1001)
    rows=[r for r in load_csv(args.stats/"growth.csv") if float(r["half_width"])==.25]
    points=OPT+np.array([-.25,0.,.25])
    f=plt.figure(figsize=(6.1,3.26))
    a=f.add_axes([.128,.20,.846,.65])
    a.grid(axis="y",lw=.53,color=GRID)
    a.axhline(0,color=STEEL,lw=.82)
    for shade in points:
        a.axvline(shade,color=STEEL,lw=.8,ls=(0,(2,3)),zorder=-1)
    for name,label,c,ls,marker in (("early","First three periods",BLUE,"--","s"),
                                  ("seasonal","Full amplitude",TEAL,"-","o"),
                                  ("constant","Steady irradiance",RUST,(0,(5,1.8,1.1,1.8)),"^")):
        v=values[:,names.index(name),:]
        a.fill_between(grid,*np.quantile(v,[.25,.75],axis=0),color=c,alpha=.12,lw=0)
        a.plot(grid,v.mean(axis=0),color=c,lw=1.6,ls=ls,label=label)
        sample=[r for r in rows if r["period"]==name]
        y=np.mean([[float(r[k]) for k in ("dark","gray","light")] for r in sample],axis=0)
        a.scatter(points,y,s=30,marker=marker,color=c,edgecolor="white",lw=.55,zorder=3)
    a.set(xlim=(0,1),ylim=(-.064,.022),xlabel="Albedo of a rare shade",
          xticks=[0,.2,.4,.6,.8,1],yticks=[-.06,-.04,-.02,0,.02],
          ylabel="Mean log multiplier")
    f.legend(*a.get_legend_handles_labels(),loc="upper center",ncol=3,
             bbox_to_anchor=(.515,1.008),columnspacing=1.65,handlelength=2.7)
    save(f,"growth",args)


def thermal(args):
    with np.load(args.data/"trajectories.npz") as z:
        T=z[MAIN+"T"]
        light=z[MAIN+"L"]
        ref=temperature(OPT,light)
        all_living=np.stack([z[k] for k in z if k.endswith("_T") and k.startswith("gradual")])
        all_fixed=np.stack([temperature(OPT,z[k]) for k in z if k.endswith("_L") and k.startswith("gradual")])
    with np.load(args.data/"seasonal_groups.npz") as z:
        p,dark,pale=z[MAIN.rstrip("_")][:-1].T
    A=(1-p)*dark+p*pale
    np.testing.assert_allclose(temperature(A,light),T,rtol=0.,atol=2.e-12)
    f=plt.figure(figsize=(6.1,4.28))
    a=f.add_axes([.124,.795,.540,.154])
    b=f.add_axes([.124,.540,.540,.193])
    c=f.add_axes([.124,.145,.540,.323])
    h=f.add_axes([.751,.145,.220,.323])
    for y,letter in zip((.989,.757,.495),"ABC"):
        panel(f,.008,y,letter)
    panel(f,.697,.503,"D")
    x=np.arange(121)
    for ax in (a,b,c):
        ax.set_xlim(0,120)
        for t in (30,60,90):
            ax.axvline(t,c=GRID,lw=.65,zorder=-1)
        if ax!=c:
            ax.set(xticks=[])
            ax.spines["bottom"].set_visible(False)
    a.plot(x,light[:121],c=INK,lw=1.2,label="Relative irradiance")
    a.set(ylim=(.48,2.1),yticks=[.6,1.2,1.8],ylabel="Irradiance, $L$")
    b.plot(x,p[:121],c=GOLD,lw=1.35,ls=(0,(1.15,1.25)),label="Share of light daisies")
    b.plot(x,A[:121],c=BLUE,lw=1.35,label="Planetary albedo")
    b.axhline(OPT,c=STEEL,lw=.95,ls=(0,(4,2)),label="Founding gray")
    b.set(ylim=(.15,.85),yticks=[.2,.5,.8],ylabel="Fraction")
    for ax in (c,h):
        ax.axhspan(TOPT-BAND,TOPT+BAND,color=PALE,zorder=-2)
        ax.axhline(TOPT,c=STEEL,lw=.7)
        ax.set_ylim(235,340)
    c.plot(x,ref[:121],lw=1.2,c=RUST,ls="--",label="Fixed gray surface")
    c.plot(x,T[:121],lw=1.6,c=TEAL,label="Living planet")
    c.set(xticks=[0,30,60,90,120],xticklabels=["0","3","6","9","12"],yticks=[250,270,290,310,330],
          xlabel="Lifetimes at full amplitude",ylabel="Temperature (K)")
    edges=np.arange(235,341)
    for array,color,ls in ((all_fixed,RUST,"--"),(all_living,TEAL,"-")):
        hist=np.array([np.histogram(t,bins=edges)[0] for t in array])
        assert (hist.sum(axis=1)==540).all()
        h.stairs(100*hist.mean(axis=0)/540,edges,color=color,lw=1.2,ls=ls,orientation="horizontal")
    h.set(xlim=(0,6.45),xticks=[0,2,4,6],yticks=c.get_yticks(),xlabel="Readings per bin (%)")
    for ax,y in ((a,.93),(b,.768),(c,.59)):
        f.legend(*ax.get_legend_handles_labels(),loc="center left",bbox_to_anchor=(.687,y),
                 handlelength=1.8,borderaxespad=0.,handletextpad=.55,labelspacing=.45)
    save(f,"thermal",args)


def decoding(args):
    with np.load(args.data/"binary.npz") as z:
        part=slice(9,19)
        A=z[MAIN+"A"][part].ravel()
        T=z[MAIN+"T"][part].ravel()
        word=z[MAIN+"bits"][part].astype(int)
    ref=temperature(OPT,np.where(word,HIGH,LOW))
    end=np.arange(9,100,10)
    assert np.array_equal((A[end]>OPT).astype(int),word) and np.all(classes(T[end])==1)
    f=plt.figure(figsize=(6.1,4.39))
    a=f.add_axes([.133,.73,.836,.148])
    b=f.add_axes([.133,.48,.836,.180])
    c=f.add_axes([.133,.135,.836,.275])
    for y,letter in zip((.927,.70,.446),"ABC"):
        panel(f,.009,y,letter)
    x=np.arange(100)
    for ax in (a,b,c):
        ax.set_xlim(-.5,99.5)
        for t in range(10,100,10):
            ax.axvline(t-.5,c=GRID,lw=.65,zorder=-1)
        if ax!=c:
            ax.set(xticks=[])
            ax.spines["bottom"].set_visible(False)
    a.stairs(word, np.arange(11)*10-.5,baseline=None,color=INK,lw=1.45)
    a.set(yticks=[0,1],yticklabels=["Dim","Bright"],ylim=(-.25,1.25),ylabel="Irradiance")
    for j,k in enumerate(word):
        a.text(j*10+4.5,1.52,str(k),ha="center",va="bottom",fontsize=9.6,weight="bold")
    b.plot(x,A,color=BLUE,lw=1.45)
    b.axhline(OPT,c=STEEL,ls=(0,(3,2)),lw=.95)
    b.scatter(end,A[end],s=17,c=BLUE,zorder=3)
    b.set(yticks=[.56,.63,.70],ylim=(.549,.712),ylabel="Albedo")
    c.axhspan(TOPT-BAND,TOPT+BAND,color=PALE,zorder=-2)
    c.stairs(ref,np.arange(11)*10-.5,baseline=None,ls="--",color=RUST,lw=1.25,label="Fixed")
    c.plot(x,T,color=TEAL,lw=1.4,label="Living")
    c.scatter(end,T[end],c=TEAL,s=17,zorder=3)
    c.set(yticks=[275,295,315],ylim=(269,322),ylabel="Temperature (K)",
          xticks=4.5+np.arange(10)*10,xticklabels=np.arange(10,20),xlabel="Interval")
    save(f,"reconstruction",args)


def map_frequencies(logp, amplitudes, frequencies, x, y):
    """Bilinear interpolation in log period and amplitude within the sampled range."""
    # Use one set of nonnegative weights for the three frequencies at each point.
    def along_axis(knots, target, values):
        if target.min() < knots[0] or target.max() > knots[-1]:
            raise ValueError("The map cannot extend beyond the observed conditions")
        j = np.searchsorted(knots, target, side="right").clip(1, len(knots)-1)
        w = ((target - knots[j-1]) / (knots[j] - knots[j-1]))[:, None, None]
        return (1-w)*values[j-1] + w*values[j]

    rows = along_axis(logp, x, frequencies.swapaxes(0, 1)).swapaxes(0, 1)
    return along_axis(amplitudes, y, rows)


def period_map(args, *, lifetimes=True, name="phase"):
    """The independent forcing experiments of Figure 4, with a common peak rule."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import to_rgb
    from phase import BINS, SEEDS, load_map
    from switch import AMP, L0

    z = load_map()
    with np.load(HERE/"inputs/figure_samples.npz") as samples:
        z.update({name:samples[name] for name in ("pers","gray","two")})
    f = plt.figure(figsize=(6.1, 6.38))
    amber, gray = "#E8A32E", "#AEBAC3"
    def heading(x, y, letter, title):
        panel(f, x, y, letter)
        f.text(x+.038, y-.002, title, size=9.6, va="top", ha="left", weight="bold")

    def bars(ax, edges, values, color):
        ax.bar(edges[:-1], 100*values/values.sum(), width=np.diff(edges), align="edge",
               color=color, ec="white", lw=.13, zorder=2)

    # A and B describe continuous phase. C pools eight observations of one population.
    a = f.add_axes([.092, .791, .189, .155])
    b = f.add_axes([.398, .791, .207, .155])
    c = f.add_axes([.723, .791, .250, .155])
    heading(.010, .992, "A", "Irradiance cycle")
    heading(.315, .992, "B", "Time at each level")
    heading(.643, .992, "C", "Evolved population")
    t = np.linspace(0, 1, 401)
    for lo, hi in ((-1, -.6), (.6, 1)):
        a.axhspan(L0+AMP*lo, L0+AMP*hi, color="#FDF0D4", lw=0)
        b.axvspan(L0+AMP*lo, L0+AMP*hi, color="#FDF0D4", lw=0)
    a.plot(t, L0+AMP*np.sin(2*np.pi*t), lw=1.8, color=GOLD)
    a.set(xlim=(0, 1), ylim=(.56, 1.96), xticks=[0, .5, 1], xticklabels=["0", "½", "1"],
          yticks=[.63, 1.26, 1.89], xlabel="Fraction of cycle")
    x = np.linspace(-1, 1, 61)
    bars(b, L0+AMP*x, np.diff(np.arcsin(x))/np.pi, amber)
    b.set(xlim=(.63, 1.89), ylim=(0, 8.7), xticks=[.63, 1.26, 1.89], yticks=[0, 4, 8],
          xlabel="Relative irradiance", ylabel="Time (%)")
    c.axvspan(0, z["limits"][0], color="#EBF0F6", lw=0)
    c.axvspan(z["limits"][1], 1, color="#EBF0F6", lw=0)
    bars(c, BINS, z["pooled"], BLUE)
    for lim in z["limits"]:
        c.axvline(lim, color=INK, ls=":", lw=1.05, zorder=3)
    c.set(xlim=(0, 1), ylim=(0, 5.3), xticks=[0, .5, 1], yticks=[0, 2, 4],
          xlabel="Daisy albedo", ylabel="Daisies (%)")

    d = f.add_axes([.104, .461, .373, .179])
    e = f.add_axes([.616, .461, .354, .179])
    heading(.010, .708, "D", "Long and short cycles")
    heading(.516, .708, "E", "Different founders")
    bars(d, BINS, z["slow"], gray)
    d.stairs(100*z["fast"]/z["fast"].sum(), BINS, color=BLUE, lw=1.35, zorder=3)
    # Each update replaces one tenth of the population in every panel.
    def period_labels(values):
        return [f"{v/10:g}" if lifetimes else f"{v:,}" for v in values]

    unit = "daisy lifetimes" if lifetimes else "updates"
    slow, fast = ("400 lifetimes", "4 lifetimes") if lifetimes else (r"$P=4{,}000$", r"$P=40$")
    d.legend(handles=[Patch(fc=gray, label=slow),
                      Line2D([0], [0], color=BLUE, lw=1.35, label=fast)],
             loc="upper left", handlelength=1.1, borderaxespad=.03, labelspacing=.24,
             handletextpad=.45)
    d.set(xlim=(0, 1), ylim=(0, 10.4), xticks=[0, .25, .5, .75, 1],
          xticklabels=["0", "0.25", "0.5", "0.75", "1"], yticks=[0, 5, 10],
          xlabel="Daisy albedo", ylabel="Daisies (%)")
    e.axhline(.35, color=STEEL, ls=":", lw=1)
    e.set_xscale("log")
    for key, label, style, color in (("gray", "Near gray", "o-", BLUE), ("two", "Two groups", "s--", GOLD)):
        m, s = z[key].mean(1), z[key].std(1)
        e.fill_between(z["pers"], m-s, m+s, lw=0, color=color, alpha=.16)
        e.plot(z["pers"], m, style, color=color, label=label, ms=3.2, lw=1.2)
    e.set(xlim=(5800, 21), ylim=(-.055, 1.135), xticks=[4000, 400, 40],
          xticklabels=period_labels([4000, 400, 40]), yticks=[0, .5, 1],
          xlabel=f"Period ({unit})", ylabel="Split score")
    e.minorticks_off()
    e.legend(loc="upper left", handlelength=1.45, borderaxespad=.03, labelspacing=.24,
             handletextpad=.45)

    # Interpolate the outcome frequencies before mixing colors.
    heading(.010, .379, "F", "Period and amplitude of the irradiance cycle")
    fills = ["#D8DFE4", BLUE, "#BB5024"]
    handles = [Patch(fc=color, label=label) for color, label in
               zip(fills, ("Survived without a split", "Split", "Reproduction ceased"))]
    f.legend(handles=handles, loc="upper center", bbox_to_anchor=(.531,.339),
             ncol=3, handlelength=1, columnspacing=1.5, handletextpad=.45, borderaxespad=0)
    logp, amps = np.log(z["periods"]), z["amps"]
    # Sampling density affects only the drawing. Center its outer pixels on the data limits.
    x = np.linspace(logp[0], logp[-1], 1+36*(len(logp)-1))
    y = np.linspace(amps[0], amps[-1], 1+36*(len(amps)-1))
    dx, dy = (x[1]-x[0])/2, (y[1]-y[0])/2
    extent = (x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy)
    palette = np.array([to_rgb(c) for c in fills])
    for i, sd in enumerate(z["mut"]):
        ax = f.add_axes([.107+i*.305, .091, .256, .179])
        split, failed = z["split"][i], z["failed"][i]
        frequencies = np.stack((SEEDS-split-failed, split, failed), axis=-1)/SEEDS
        field = map_frequencies(logp, amps, frequencies, x, y)
        ax.imshow(field @ palette, extent=extent, origin="lower", aspect="auto",
                  interpolation="none")
        ax.contour(x, y, field[..., 1], levels=[.5], colors="white", linewidths=.7)
        ax.set(xlim=(x[-1], x[0]), ylim=(amps[0], amps[-1]), xticks=np.log([4000, 375, 35, 8]),
               xticklabels=period_labels([4000, 375, 35, 8]), yticks=L0*np.array([.2,.35,.5,.65,.79]))
        ax.set_title(f"Mutation SD {sd:.3f}", fontsize=8.9, pad=5)
        if i == 0:
            ax.set(yticklabels=["20","35","50","65","79"],ylabel="Swing (% of mean)")
        else:
            ax.set(yticks=[])
        if i == 1:
            for color, width in ((INK, 1.8), ("white", .9)):
                ax.scatter(np.log([375, 35, 14]), [.625]*3, s=21, facecolors="none",
                           edgecolors=color, linewidths=width, zorder=4)
    f.text(.542,.009,f"Period ({unit}, shorter cycles to the right)", ha="center",
           va="bottom", size=9.5)
    save(f, name, args)


def learning(args):
    """Render the longitudinal and matched tests with their archived plotting code."""
    draw = HERE.parents[1]/"experiments/learning/draw.py"
    command = [sys.executable, "-B", draw, "--out", args.out]
    if args.preview:
        command.extend(["--preview", args.preview])
    subprocess.run(command, check=True)


def paired_transfer(args):
    """Match the first example as in transfer.py and score every completed pair."""
    study = HERE.parents[1]/"experiments/paired"
    # Use the same preparation as the archived experiment, including the three
    # rounds with mutation. verify.py replays all trials independently.
    import runpy
    search_path = sys.path.copy()
    try:
        pairs = runpy.run_path(str(study/"transfer.py"))["pairs"]
        seed, states = next(pairs())
    finally:
        sys.path[:] = search_path
    assert seed == 7
    rows = load_csv(study/"data/seeds.csv")
    f = plt.figure(figsize=(6.1, 2.64))
    a = f.add_axes([.108, .222, .344, .515])
    b = f.add_axes([.663, .222, .314, .515])
    panel(f,.007,.982,"A")
    panel(f,.504,.982,"B")
    f.text(.058,.935,"Shades in one pair",weight="bold",va="center",size=10)
    f.text(.555,.935,"Error across 83 pairs",weight="bold",va="center",size=10)
    groups = [("gradual", "With cycles", TEAL, "o"),
              ("weather", "Without cycles", RUST, "s")]
    for history, name, color, marker in groups:
        x = states[history,1]
        assert len(x)==N and abs(x.mean()-OPT)<1.e-12
        h, edges = np.histogram(x, bins=40, range=(0.,1.))
        assert h.sum()==N
        a.bar(edges[:-1],100*h/N,width=.025,align="edge",color=color,alpha=.86)
    a.axvline(OPT,ls=(0,(3,2)),lw=1,color=INK,ymax=.84)
    a.text(OPT,26.8,"Mean",ha="center",size=8.9)
    a.set(xlim=(0,1),ylim=(0,31),xticks=[0,.25,.5,.75,1],
          xticklabels=["0",".25",".50",".75","1"],yticks=[0,10,20,30],
          xlabel="Individual albedo",ylabel="Daisies (%)")
    a.grid(axis="y",lw=.48,color=GRID)
    for y,probe in ((1,"changed"),(0,"steady")):
        scores={int(v["seed"]):(float(v["gradual_rms"]),float(v["weather_rms"]))
                for v in rows if v["matched"]=="1" and v["probe"]==probe}
        assert len(scores)==83
        errors=np.array(list(scores.values()))
        assert np.all((errors[:,0]<errors[:,1]) if y else (errors[:,0]>errors[:,1]))
        lo, med, hi=np.percentile(errors,[10,50,90],axis=0)
        b.plot(med,[y,y],color=GRID,lw=2)
        for j,(_,name,color,marker) in enumerate(groups):
            b.plot([lo[j],hi[j]],[y,y],lw=2.2,color=color)
            b.plot(med[j],y,marker=marker,ms=6.9,mfc=color,mec="white",mew=.7,
                   label=name if y else None,ls="none")
            b.text(med[j],y+.185,f"{med[j]:.1f}",weight="bold",ha="center",
                   va="bottom",fontsize=9.6,color=color)
    b.set(xlim=(-.28,8.74),ylim=(-.37,1.66),yticks=[0,1],
          yticklabels=["Light\nunchanged","Light\nchanged"],xticks=[0,2,4,6,8],
          xlabel="Temperature error (K)")
    b.grid(axis="x",lw=.48,color=GRID)
    b.tick_params(axis="y",length=0,pad=6)
    b.spines["left"].set_visible(False)
    f.legend(*b.get_legend_handles_labels(),loc="center",ncol=2,
             bbox_to_anchor=(.50,.815),columnspacing=2.6,handlelength=1,handletextpad=.45)
    save(f,"paired",args)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=HERE/"data/gray")
    parser.add_argument("--stats",type=Path,default=HERE/"results/gray")
    parser.add_argument("--out",type=Path,default=HERE.parent/"figures")
    parser.add_argument("--preview",type=Path)
    parser.set_defaults(check=None)
    args=parser.parse_args()
    save(diagram(args.data),"regulator",args)
    for draw in (foundation,period_map,thermal,paired_transfer,decoding,separation,growth,learning):
        draw(args)


if __name__=="__main__":
    main()
