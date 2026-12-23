"""Regenerate the existing WP0288 supplementary Figures S3 and S16."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wp0288-mpl"))
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "output/figures"
import diagrams as d
from diagrams import plt, INK, RUST, TEAL, GRID, PALE, STEEL, TOPT, A0, BLUE, GOLD

DEFAULT_COMPANION = ROOT
BAND = 0.5 / np.sqrt(d.K)


def response(data, experiments):
    fig = plt.figure(figsize=(7.1, 5.18))
    with np.load(data / "trajectories.npz") as z:
        T, L = z["gradual_7_T"], z["gradual_7_L"]
    with np.load(data / "seasonal_groups.npz") as z:
        p, dark, pale = z["gradual_7"][:-1].T
    A = (1-p)*dark + p*pale
    equilibrium = lambda a: (d.S*L*(1-a)/d.SIGMA)**.25
    np.testing.assert_allclose(T, equilibrium(A), atol=2e-12, rtol=0)
    x = np.arange(121)/10
    a = d.axes(fig,.65,3.83,2.72,.72)
    b = d.axes(fig,.65,2.37,2.72,.85)
    c = d.axes(fig,.65,.56,2.72,1.19)
    for letter, y, title in [("A",4.72,"Sunlight during four cycles"),("B",3.42,"Shades and reflectivity"),
                              ("C",1.94,"Planetary temperature")]:
        d.heading(fig,.02,y,letter,title)
    for ax in (a,b,c):
        ax.set_xlim(0,12)
        for t in (3,6,9):
            ax.axvline(t, color=GRID, lw=.65, zorder=-1)
        if ax != c:
            ax.set(xticks=[])
            ax.spines["bottom"].set_visible(False)
    a.plot(x,L[:121],c=INK,lw=1.1)
    a.set(ylim=(.46,2.09),yticks=[.6,1.2,1.8],ylabel="Irradiance, $L$")
    b.plot(x,p[:121],c=GOLD,lw=1.4,ls=(0,(1.15,1.25)),label="Light daisies")
    b.plot(x,A[:121],c=BLUE,lw=1.35,label="Albedo")
    b.axhline(A0,c=STEEL,lw=.95,ls=(0,(4,2)),label="Gray")
    b.set(ylim=(.14,.86),yticks=[.2,.5,.8],ylabel="Fraction")
    c.axhspan(TOPT-BAND,TOPT+BAND,color=PALE,lw=0)
    c.axhline(TOPT,c=STEEL,lw=.7)
    c.plot(x,equilibrium(A0)[:121],lw=1.15,c=RUST,ls="--",label="Fixed gray")
    c.plot(x,T[:121],lw=1.45,c=TEAL,label="Living surface")
    c.set(xticks=[0,3,6,9,12],ylim=(235,340),yticks=[250,270,290,310,330],
          xlabel="Lifetimes at full amplitude",ylabel="Temperature (K)")
    for ax,num in ((b,3),(c,2)):
        ax.legend(loc="upper center", bbox_to_anchor=(.47,-.02 if ax==b else -.425),
                  ncol=num, handlelength=1.65, columnspacing=.94, handletextpad=.38,
                  borderaxespad=0, frameon=False, fontsize=7.65)
    d.heading(fig,3.68,4.72,"D","Feedback during a sustained change in light")
    D = d.axes(fig,4.26,3.07,2.69,1.40)
    track = pd.read_csv(experiments / "controls/data/consequence.csv")
    track = track[track.signal.isin(["closed","held","return"]) & (track.step <= 9)]
    assert len(track) == 83*3*2*10
    assert track[track.step<=1].groupby(["seed","sign","step"]).fingerprint.nunique().eq(1).all()
    error = np.sqrt(((track["T"]-TOPT)**2).groupby([track.signal,track.seed,track.step]).mean())
    for arm, col, mark, ls, label, expected in (
        ("held", RUST, "s", "--", "Withheld", [9.1, 2., 5., 40.]),
        ("return", BLUE, "^", (0,(1,1.3)), "Restored after two updates", [9.1,2.,5.,1.9]),
        ("closed", TEAL, "o", "-", "Intact", [9.1,2.,1.3,1.9])
    ):
        lo, med, hi = np.percentile(error.loc[arm].unstack().to_numpy(), [10,50,90], axis=0)
        assert np.round(med[[0,1,2,9]],1).tolist() == expected
        D.fill_between(range(10),lo,hi,color=col,alpha=.14,lw=0)
        D.plot(med,c=col,ls=ls,marker=mark,mfc="white" if arm!="closed" else col,
               ms=3.65,lw=1.4,label=label)
    D.set(xlim=(-.28,9.28), ylim=(-1.5,45.5), xticks=[0,1,2,3,4,5,6,7,8,9],
          yticks=[0,10,20,30,40], ylabel="RMS error (K)", xlabel="Updates after the change")
    D.legend(loc="upper left",frameon=False,fontsize=7.6,handlelength=1.7,handletextpad=.4)
    d.heading(fig,3.68,2.24,"E","Reassigning reflectivity")
    E = d.axes(fig,4.26,.56,1.60,1.42)
    trials = pd.read_csv(experiments / "local_cooling/data/steps.csv")
    n = trials.groupby(["seed","pairing"]).size().unstack()
    assert len(n) == 83 and set(n.index)==set(track.seed)
    assert ((n.original==1)&(n.random==24)&(n.reversed==1)).all()
    scores = trials.groupby(["seed","pairing"])[["initial","after_one","after_two"]].median()
    for arm, col, mark, ls, label, expected in (
        ("reversed", RUST, "^", "-", "Reversed", [9.1,14.6,20.3]),
        ("random", STEEL, "s", "--", "Random", [9.1,9.1,9.1]),
        ("original", TEAL, "o", "-", "Original", [9.1,2.,1.3])
    ):
        med = scores.groupby("pairing").median().loc[arm].values
        assert np.round(med,1).tolist() == expected
        E.plot(med,c=col,ls=ls,marker=mark,ms=4.0,lw=1.5)
        E.text(2.23,med[2],f"{label}  {med[2]:.1f}",color=col,weight="bold",va="center",size=7.85)
    E.set(xlim=(-.09,2.12),ylim=(-.5,22),xticks=[0,1,2],yticks=[0,5,10,15,20],
          ylabel="RMS error (K)",xlabel="Updates after the change")
    for ax in (D,E):
        ax.grid(axis="y",color=GRID,lw=.5)
    # Leave space for the common legend below the plotted traces.
    for ax in fig.axes:
        box = ax.get_position()
        ax.set_position([box.x0, box.y0+.25/5.18,box.width,box.height])
    for txt in fig.texts:
        x,y = txt.get_position()
        txt.set_position((x,y+.25/5.18))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--companion",type=Path,default=DEFAULT_COMPANION)
    parser.add_argument("--out",type=Path,default=FIG)
    parser.add_argument("--preview",type=Path)
    parser.add_argument("--check",type=Path,help="Directory containing figcheck's overlap.py")
    opts = parser.parse_args()
    opts.out.mkdir(exist_ok=True,parents=True)
    if opts.preview:
        opts.preview.mkdir(exist_ok=True,parents=True)
    if opts.check:
        sys.path.insert(0,str(opts.check))
        import overlap
    data = opts.companion / "src/daisyworld/data/gray"
    experiments = opts.companion / "experiments"
    problems = []
    figures = [("response",response(data,experiments),6.28),
               ("communication",d.communication(opts.companion),5.46)]
    for name,fig,width in figures:
        if opts.check:
            problems.extend(overlap.check(fig, name=name, textwidth_in=width,
                                          min_pt=6.0, check_clipping=True))
        fig.savefig(opts.out/(name+".pdf"),dpi=450,metadata={"CreationDate":None,"ModDate":None})
        if opts.preview:
            fig.savefig(opts.preview/(name+".png"),dpi=150)
        plt.close(fig)
    if problems:
        raise SystemExit(f"Review {len(problems)} figure issues.")


if __name__=="__main__":
    main()
