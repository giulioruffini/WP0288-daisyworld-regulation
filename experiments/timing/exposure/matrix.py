"""Draw the paired median errors and retain the exposure losses next to each row."""
import argparse
import os
from pathlib import Path
from statistics import median
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"wp0288-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from compare import A, P, SEEDS, complete, read

HERE = Path(__file__).resolve().parent
NAVY, TEAL, MUTE = "#172F42", "#05766F", "#476372"
mpl.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","text.color":NAVY})


def matrix(out, check=False):
    histories, tests = read(HERE/"data")
    fig = plt.figure(figsize=(6.8,2.14))
    for j,a in enumerate(A):
        alive = {p: complete(tests,a,p,1) for p in P}
        used = [p for p in P if alive[p]]
        common = set.intersection(*(alive[p] for p in used))
        assert len(common) == (100,81)[j]
        errors = {(p,q):median([float(tests[a,p,s,1,q]["error"]) for s in common])
                  for p in used for q in P}
        ax = fig.add_axes([.005+j*.511,.022,.479,.96])
        ax.set_xlim(0,5.55)
        ax.set_ylim(0,5.6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_axis_off()
        def label(x,y,s,weight="normal",color=NAVY,size=8.5,ha="center"):
            ax.text(x,y,s,ha=ha,va="center",fontsize=size,color=color,weight=weight)
        label(.04,5.17,("A    Moderate variation","B    Large variation")[j],
              "bold",size=10,ha="left")
        label(.58,4.21,"Prior",color=MUTE,size=8)
        label(.58,3.54,"period",color=MUTE,size=8)
        label(1.82,4.21,"Starts",color=MUTE,size=8)
        label(1.82,3.54,"retained",color=MUTE,size=8)
        label(4.01,4.21,"Test period",color=MUTE,size=8)
        for k,q in enumerate(P):
            label(3.01+k,3.54,str(q),"bold")
        for i,p in enumerate(P):
            y = 2.64-i*1.04
            survived = sum(histories[a,p,s]["steps"]=="1380" for s in SEEDS)
            assert survived == len(alive[p])
            label(.58,y,str(p),"bold")
            label(1.82,y,str(survived))
            if p not in used:
                ax.add_patch(Rectangle((2.54,y-.47),2.94,.94,fc="#F6EFEB",ec="none"))
                label(4.01,y,"No survivors",color="#8A421F",size=8)
                continue
            for k,q in enumerate(P):
                winner = errors[p,q] == min(errors[t,q] for t in used)
                face = TEAL if winner else "#E9F0F4"
                ax.add_patch(Rectangle((2.54+k,y-.47),.94,.94,fc=face,ec="none"))
                if p == q:
                    ax.add_patch(Rectangle((2.56+k,y-.447),.9,.894,fc="none",ec=NAVY,lw=1.2))
                label(3.01+k,y,f"{errors[p,q]:.1f}",weight="bold" if winner else "normal",
                      color="white" if winner else NAVY,size=9.2)
    fig.savefig(out,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.set_defaults(check=None)
    args=parser.parse_args()
    matrix(args.out,args.check)
