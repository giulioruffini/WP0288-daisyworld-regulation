"""Audit reproductive eligibility in each light-cycle trial without changing the draws.

Run beside factorial.py. Use --write with an empty output directory to export
the register. Columns n01 to n30 count possible parents before each update.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from gzip import compress
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import cohorts as archive
from tables import check_csv_bytes
import feedback_history as history
import factorial as f

DATA = Path(__file__).parent / "data"


def family(job):
    row, trials = job
    seed = int(row["seed"])
    source = row["signal"]
    states = []
    history.recover(row, final_cycle=states)
    sw = f.sw
    out = []
    for trial in trials:
        phase, mode = trial["phase"], trial["test"]
        x = states[phase-1].copy()
        assert history.digest(x) == trial["start"]
        draws = f.draws(seed, phase, 60, 60221)
        running = True
        for cycle in (1, 2):
            counts, temps = [], []
            hot = cold = 0
            valid_start = running
            for j in range(30):
                level = f.CYCLE[(phase+j) % 30]
                A = x.mean()
                a = sw.OPT if mode == "separate" else A
                b = A if mode == "closed" else sw.OPT
                delta = history.temperature(a,level) + sw.Q * (b-x) - sw.TOPT
                count = int(np.count_nonzero(np.abs(delta) < sw.K**(-.5)))
                counts.append(count)
                if count == 0:
                    assert (delta > 0).all() or (delta < 0).all()
                    hot += int(delta[0] > 0)
                    cold += int(delta[0] < 0)
                T, filled = f.replace(x,level,mode,draws[30*(cycle-1)+j])
                assert filled == (count > 0)
                assert (not filled) == bool((trial[f"miss{cycle}"] >> j) & 1)
                temps.append(T)
            assert history.digest(x) == trial[f"end{cycle}"]
            error = np.sqrt(np.mean((np.array(temps)-sw.TOPT)**2))
            assert abs(error-trial[f"rms{cycle}"]) < 6e-10
            missed = counts.count(0)
            assert hot+cold == missed
            if missed:
                running = False
            status = "not_reached" if not valid_start else ("failed" if missed else "completed")
            line = dict(seed=seed, phase=phase, evolution=source, test=mode, cycle=cycle,
                        status=status, first_blocked=(counts.index(0)+1 if missed else 0),
                        all_hot=hot, all_cold=cold,
                        min_eligible=min(counts), max_eligible=max(counts),
                        any_ineligible=sum(n < sw.N for n in counts),
                        below_800=sum(0 < n < sw.D for n in counts),
                        rms_if_completed=error if running else np.nan,
                        rms_continuation=error)
            line.update({f"n{j:02d}":c for j,c in enumerate(counts,1)})
            out.append(line)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=archive.PROJECT)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--out",type=Path,default=DATA)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    archive.args = args
    h = archive.experiment("temperature/data/histories.csv")
    h = h[h.series.eq("sine") & h.signal.isin(f.SOURCES)]
    trials = pd.read_csv(DATA/"feedback_cycles.csv.gz")
    groups = {k:d.to_dict("records") for k,d in trials.groupby(["seed","evolution"])}
    jobs = [(r,groups[r["seed"],r["signal"]]) for r in h.to_dict("records")]
    jobs.sort(key=lambda t:(t[0]["signal"]=="thermal",t[0]["seed"]))
    assert len(jobs)==300
    results = []
    with TemporaryDirectory() as work:
        (Path(work) / "switch.py").write_bytes(archive.blob("src/daisyworld/switch.py").read())
        with ProcessPoolExecutor(args.workers,initializer=f.start,initargs=(work,)) as pool:
            for n, rows in enumerate(pool.map(family,jobs),1):
                results.extend(rows)
                if n%20 == 0:
                    print(n,"of 300 histories",flush=True)
    table = pd.DataFrame(results).sort_values(["seed","phase","evolution","test","cycle"])
    assert len(table)==42000
    dest = args.out / "eligibility.csv.gz"
    raw = table.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
    if args.write:
        with dest.open("xb") as fp:
            fp.write(compress(raw,mtime=0))
    check_csv_bytes(dest, raw)
    print("All 1,260,000 parent counts match the interruption records and terminal populations.")
    for key, block in table.groupby(["evolution","test","cycle","status"]):
        print(key,len(block),int(block.any_ineligible.gt(0).sum()),int(block.below_800.gt(0).sum()),
              int(block.all_hot.gt(0).sum()),int(block.all_cold.gt(0).sum()),block.min_eligible.min())


if __name__=="__main__":
    main()
