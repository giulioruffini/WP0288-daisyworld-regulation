"""Extend the earlier acquisition survey below its shortest sampled cycle."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/daisyworld"))
from phase import simulate,load_map,cell_index,SEEDS,MUT

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    data=load_map()
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=5) as pool, (folder/"below_eight.csv").open("w") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["period","amplitude","seed","lost","split","depth"])
        for amp in [.25,.304,.357,.464,.625]:
            for p in (8,3,4,5,6,7):
                scores=list(pool.map(simulate,[(p,amp,MUT,j,"gray") for j in range(SEEDS)]))
                split=sum(v is not None and v>.35 for v in scores)
                if p==8:
                    i=cell_index(data,(MUT,amp,p))
                    assert split==data["split"][i] and scores.count(None)==data["failed"][i]
                for j,v in enumerate(scores):
                    out.writerow([p,amp,j,int(v is None),int(v is not None and v>.35),v])
                f.flush()
                print("%.1f"%(time.monotonic()-t),amp,p,split,scores.count(None),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
