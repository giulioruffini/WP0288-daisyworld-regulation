"""Change replacements per local year while keeping lifetime exposure fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from seasonal import ROOT, write_csv, stats, resolve
from season_stability import Surface
from finite_seasons import seeds, initial, run as events, END

LONGER=(10,12,15,20,30,60,120)


def trajectory(period,cells):
    n=(cells//200)*max(64,int(8*period))
    surface=Surface(cells,n,period,.36)
    years=int(END/period)
    _,start,_,_=resolve(surface.base,period,.36,0.,years-1,n)
    r,end,z,_=resolve(surface.base,period,.36,0.,years,n)
    track=[]
    change,_=surface.residual(start,record=track)
    # Reintegrate the last year in Python, retaining every distribution.
    assert np.max(abs(start+change-end))<1.e-11
    assert np.max(abs(np.array(track)@surface.a-z[:,1]))<1.e-11
    obs=[stats(surface.a,f) for f in track]
    return dict(cells=cells,**r,**stats(surface.a,end),
                split_fraction=np.mean([s["split"] for s in obs]),
                pol_avg=np.mean([s["pol"] for s in obs]))


def main(path,workers):
    path.mkdir(exist_ok=True,parents=True)
    records=[]
    with ThreadPoolExecutor(workers) as pool:
        starts=list(pool.map(initial,sorted(seeds(30))))
        for p in LONGER:
            rows=[r for r,_ in pool.map(events,[(x,(p,.36,0.)) for x in starts])]
            records.extend(rows)
            print(p,END//p,"years",sum(r["split"] for r in rows),"split",
                  sum(r["missed"] for r in rows),"missed",
                  np.median([r["pol"] for r in rows]),np.median([r["gain"] for r in rows]),flush=True)
        write_csv(path/"turnover.csv",records)
    densities=[]
    for p in (.25,1,4,8,*LONGER):
        for cells in (200,400):
            r=trajectory(p,cells)
            print("density",p,cells,r["pol_avg"],r["split_fraction"],r["gain"],flush=True)
            densities.append(r)
    write_csv(path/"turnover_density.csv",densities)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    main(args.out,args.workers)
