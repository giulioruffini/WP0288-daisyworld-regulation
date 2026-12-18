"""Change the frequency at fixed exposure and average growth over each update."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

from heat_budget import RAW, simulate, write_csv

TIMES=(0., .5, 1., 2., 3., 5., 8., 12., 20., 30.)


def main(args):
    with (RAW/"status.csv").open() as f:
        source=[r for r in csv.DictReader(f) if r["history"]=="gradual"]
    assert len(source)==100
    records=[]
    t0=time.monotonic()
    args.folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for period,nodes in ((60,0),(30,4),(30,8),(60,4),(60,8)):
            for tau in TIMES:
                jobs=[(r,"budget",tau,period,nodes) for r in source]
                rows=[r for r,_ in pool.map(simulate,jobs)]
                records.extend(rows)
                print("%.1f"%(time.monotonic()-t0),period,nodes,tau,
                      *(sum(r.get(k,0) for r in rows) for k in ("alive","split","sustained","gray","transfer_halved","passive_ok")),
                      flush=True)
                write_csv(args.folder/"thermal_checks.csv",records)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--workers",type=int,default=5)
    main(ap.parse_args())
