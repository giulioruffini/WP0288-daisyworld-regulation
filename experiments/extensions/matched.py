"""Give each additional gray population all four treatments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from replay_pilot import Planet, LAST, rms, split, starting, sw

SEEDS = range(1107,1207)
ARMS = {"baseline":(0.,0.),"size":(.5,0.),"shift":(0.,.002),"combined":(.5,.002)}


def test(seed):
    rows = []
    x, ref, _ = starting(seed,"full")
    fixed_T = (sw.S*ref[-LAST:]*(1-sw.OPT)/sw.SIG)**.25
    assert len(ref)==46*sw.PERIOD and np.all(x==sw.OPT)
    for name,(size,shift) in ARMS.items():
        a, light, rng = starting(seed,"full")
        assert np.array_equal(a,x) and np.array_equal(ref,light)
        # Keep the pilot update, changing only the two declared coefficients.
        pop = Planet("paper",a,rng)
        pop.size, pop.directed = size, shift
        T, success = pop.follow(light)
        missing = np.flatnonzero(~success)
        rows.append(dict(seed=seed,arm=name,size=size,shift=shift,
                         complete=int(success.all()),missed=len(missing),
                         first_miss=int(missing[0]+1) if len(missing) else "",
                         tail_missed=int((~success[-LAST:]).sum()),
                         split=split(a),rms=rms(T[-LAST:]),fixed_rms=rms(fixed_T)))
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    with args.out.open("x",newline="") as stream, ProcessPoolExecutor(args.workers) as pool:
        for i,rows in enumerate(pool.map(test,SEEDS),1):
            if i==1:
                table = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
                table.writeheader()
            table.writerows(rows)
            if i==1 or i%10==0:
                stream.flush()
                print(i,"of",len(SEEDS),"matched histories",flush=True)
