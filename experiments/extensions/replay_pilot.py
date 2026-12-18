"""Check the staged denominators against the archived pilot. No model changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent/"studies/beyond"
sys.path.insert(0,str(PILOT))
from pilot import Planet, SEEDS, SETTINGS, LAST, rms, starting, sw

LIFE = sw.N//sw.D
assert LIFE==10 and sw.LENGTH==360*LIFE and LAST==18*sw.PERIOD


def split(x):
    return int(sw.distribution(x)[0]>.35)


def run(job):
    """Continue through pauses, recording each phase separately and jointly."""
    rule, seed = job
    x, levels, rng = starting(seed,"gradual")
    pop = Planet(rule,x,rng)
    t1, ok1 = pop.follow(levels)
    row = dict(variant=rule,seed=seed,gradual_complete=int(ok1.all()),
               gradual_error=rms(t1[-LAST:]),gradual_spread=float(x.std()),
               split=split(x),gradual_skipped=int((~ok1).sum()))
    # Preserve the sequence of random draws. For grazers also score each lifetime.
    blocks = 360 if rule=="grazers" else 1
    quiet = np.full(sw.LENGTH//blocks,sw.L0)
    temperatures = []
    skipped = 0
    two = []
    for _ in range(blocks):
        temp, ok = pop.follow(quiet)
        temperatures.append(temp)
        skipped += int((~ok).sum())
        two.append(split(x))
    row.update(calm_error=rms(np.concatenate(temperatures)[-600:]),
               calm_spread=float(x.std()),calm_split=two[-1],calm_skipped=skipped,
               split_checks=sum(two),checks=blocks)
    t3, ok3 = pop.follow(levels[-LAST:])
    row.update(return_complete=int(ok3.all()),return_skipped=int((~ok3).sum()),
               return_error=rms(t3),joint=int(ok1.all() and skipped==0 and ok3.all()))
    y, full, rng = starting(seed,"full")
    t4, ok4 = Planet(rule,y,rng).follow(full)
    row.update(atonce_complete=int(ok4.all()),atonce_skipped=int((~ok4).sum()),
               atonce_error=rms(t4[-LAST:]),atonce_split=split(y),atonce_spread=float(y.std()))
    return row


def run_table(out,workers):
    # Interleave the variants to spread the cost of the grazer calculation evenly.
    jobs = [(name,seed) for seed in SEEDS for name in SETTINGS]
    with out.open("x",newline="") as stream, ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(run,jobs,chunksize=1),1):
            if i==1:
                table = csv.DictWriter(stream,fieldnames=row.keys(),lineterminator="\n")
                table.writeheader()
            table.writerow(row)
            if i==1 or i%40==0:
                stream.flush()
                print(i,"of",len(jobs),"histories",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    run_table(args.out,args.workers)
