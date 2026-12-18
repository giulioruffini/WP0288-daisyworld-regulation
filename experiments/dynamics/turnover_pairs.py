"""Follow the two measured shades without allowing the shades to change.

The populations with mutation narrowed as turnover rose. This follow-up
asks whether changing their proportions alone could attenuate the season.
"""
import argparse
from pathlib import Path
import numpy as np
from seasonal import pair, pairs, ROOT, write_csv
from turnover import LONGER


def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    for p in (.25,1,4,8,*LONGER):
        n=max(128,int(16*p))
        for k in (n,2*n):
            rows=[pair((d,p,.36,0.,k))[0] for d in pairs()]
            assert all(r["missing"]==0 and abs(r["closure"])<1.e-7 for r in rows)
            print(p,k,len(rows),np.median([r["gain"] for r in rows]),
                  np.median([r["gray_exponent"] for r in rows]),
                  sum(r["inband"]==1 for r in rows),flush=True)
            records.extend(rows)
    write_csv(folder/"turnover_pairs.csv",records)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",nargs="?",type=Path,default=ROOT)
    main(ap.parse_args().out)
