"""Intervene on paired replacement after splitting, using identical starting individuals."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sites_switch import HERE,one,write


def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    with (HERE/"data/sites_switch.csv").open() as f:
        control={(int(r["period"]),float(r["amp"]),int(r["seed"])):r for r in csv.DictReader(f)
                 if float(r["h"])==0.5 and float(r["training"])==.36}
    with ThreadPoolExecutor(5) as pool:
        for a,p in ((.36,30),(.36,10),(.36,1),(.15,10),(.15,1),(0.,10)):
            for h in (0.,.5):
                rows=list(pool.map(one,[(.36,.5,i,a,p,h) for i in range(1,41)]))
                for r in rows:
                    if h==.5 and (p,a,r["seed"]) in control:
                        old=control[p,a,r["seed"]]
                        assert all(str(v if v is not None else "")==old[k] for k,v in r.items())
                    r.update(future=h)
                valid=[r for r in rows if r["survived"]]
                print(a,p,h,len(valid),sum(r['n_split']==40 for r in valid),
                      sum(r['end_split'] for r in valid),
                      *[round(np.median([r[k] for r in valid]),5) if valid and valid[0][k] is not None else "-"
                        for k in ["n_split","cover","rmse","fixed","minimum","sd","gain","skipped"]],flush=True)
                records.extend(rows)
                write(folder,"remove_pairing",records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
