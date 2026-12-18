"""Frozen three-class decoder on fresh random phases and independent seeds."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from residual import run,N,OPT,write
import argparse

def classify(sd):
    return "flat" if sd<.2 else "decade" if sd<.42 else "year"

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    folder=ap.parse_args().folder
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    with ThreadPoolExecutor(4) as pool:
        for i,k in enumerate(("flat","decade","year","weakD","weakY")):
            j=3001+100*i
            phases=np.random.default_rng([288,51008,i]).random(100)
            jobs=[(seed,np.full(N,OPT),"gray",k,phase) for seed,phase in zip(range(j,j+100),phases)]
            rows=[dict(r,label=classify(r["sd"])) for r,*_ in pool.map(run,jobs)]
            print(k,*[sum(r["label"]==l for r in rows) for l in ("flat","decade","year")],
                  np.percentile([r["sd"] for r in rows],[0,50,100]),np.median([r["matched2"] for r in rows]),flush=True)
            records.extend(rows)
    write(folder,"readout",records)
