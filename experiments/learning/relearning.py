"""Give both populations of the same age the same 46 cycles after the quiet interval."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from readings import AMP, CODE, END, L0, LENGTH, N, OPT, PERIOD, UNIT, load_csv, probe, update, weather


def replay(seed):
    rng = np.random.default_rng(seed)
    rng.normal(OPT,.02,N)
    err = weather(rng.normal(0,1,END), None)
    t = np.arange(END)
    amp = AMP*np.clip(t/(28*PERIOD),0,1)
    levels = (L0+amp*np.sin(2*np.pi*t/PERIOD))*(1+err)
    out = []
    with np.load(CODE/"data/founders.npz") as archive:
        for prior in ("gradual","weather"):
            pop = archive[f"identical_{prior}_{seed}_population"].copy()
            quiet_rng = np.random.default_rng([288,seed,202])
            for _ in range(LENGTH):
                if update(pop,L0,quiet_rng,True) is None:
                    raise RuntimeError(f"Unexpected stop in steady light for {seed=} {prior=}")
            replay_rng = np.random.default_rng([288,seed,203])
            record = dict(seed=seed,previous_cycles=int(prior=="gradual"),steps=END,spread=pop.std())
            for j,level in enumerate(levels):
                if j <= 60*UNIT and j%(2*PERIOD)==0:
                    scores = probe(pop,seed,prior,j)
                    record[f"error_{j//UNIT}"] = scores.get("step9","")
                if update(pop,level,replay_rng,True) is None:
                    record["steps"] = j
                    break
            out.append(record)
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args = p.parse_args()
    seeds = [int(r["seed"]) for r in load_csv(CODE/"data/gray/status.csv")
             if r["history"]=="gradual" and r["established"]=="1"]
    assert len(set(seeds))==len(seeds)==83
    fields = ["seed","previous_cycles","steps","spread"]+[f"error_{t}" for t in range(0,61,6)]
    with args.out.open("x",newline="") as out, ProcessPoolExecutor(args.workers) as pool:
        w = csv.DictWriter(out,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        for i,batch in enumerate(pool.map(replay,seeds),1):
            w.writerows(batch)
            if i%10==0 or i==len(seeds):
                print(f"{i} of {len(seeds)} pairs",flush=True)
