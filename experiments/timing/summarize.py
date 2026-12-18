"""Assemble the exploratory amplitude continuations and audit counts by seed."""
import argparse
import csv
import gzip
import io
from itertools import groupby
from pathlib import Path

HERE=Path(__file__).resolve().parent
DERIVED=HERE/"data"
MODES=("gradual","weather")


def key(r):
    return r["future"],r["amplitude"],int(r["horizon"]),int(r["seed"]),r["history"]


def table(rows):
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode()


def pack(source):
    index={}
    shared=0
    for series,k in [("sine",16),("weather",9),("long",3)]:
        files=sorted((source/series).glob("*.csv"))
        assert len(files)==k
        for path in files:
            with path.open() as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==166*(5 if series=="long" else 3)
            for r in rows:
                assert r["amplitude"]==path.stem
                assert r["future"]==("weather" if series=="weather" else "sine")
                idx=key(r)
                if idx in index:
                    assert series=="long" and int(r["horizon"])<=120
                    assert r==index[idx]
                    shared+=1
                index[idx]=r
    assert shared==3*166*3
    assert len(index)==166*(3*25+2*3)
    return [index[i] for i in sorted(index)]


def counts(rows):
    previous=None
    seen=set()
    out=[]
    for (mode,amp,horizon), block in groupby(rows,lambda r:key(r)[:3]):
        pairs={}
        for r in block:
            assert key(r) not in seen
            seen.add(key(r))
            pair=pairs.setdefault(int(r["seed"]),{})
            arm=r["history"]
            assert arm in MODES
            pair[arm]=r
            initial=int(arm=="gradual")
            assert int(r["start_split"])==initial and int(r["start_gray"])==1-initial
            assert int(r["complete"])==int(int(r["updates"])==30*horizon)
            assert int(r["continuous"])<=int(r["split"])<=int(r["final_split"])<=int(r["complete"])
            if int(r["complete"]):
                assert bool(int(r["split"]))==r["final_six"].endswith("111")
                assert int(r["continuous"])==int(int(r["streak"])==horizon+1)
            if horizon==120:
                assert int(r["ready"])==int(r["replay_steps"]=="540")
        assert len(pairs)==83
        if previous is not None:
            assert set(pairs)==previous
        previous=set(pairs)
        with_both=[v for v in pairs.values() if all(int(v[name]["complete"]) for name in MODES)]
        row=dict(future=mode,amplitude=amp,periods=horizon,joint_survival=len(with_both))
        for arm in MODES:
            for field in ("complete","split","continuous","final_split","ready"):
                row[arm+"_"+field]=("" if field=="ready" and horizon!=120 else
                                     sum(int(v[arm][field]) for v in pairs.values()))
        for one,other in (MODES,MODES[::-1]):
            row[one+"_only_split_both_alive"]=sum(v[one]["split"]=="1" and v[other]["split"]=="0"
                                                   for v in with_both)
        out.append(row)
    assert len(out)==81 and len(seen)==13446
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble",type=Path,help="Directory containing sine, weather and long")
    args=parser.parse_args()
    file=DERIVED/"continuations.csv.gz"
    short=DERIVED/"counts.csv"
    if args.assemble:
        rows=pack(args.assemble)
        checked=counts(rows)
        if file.exists() or short.exists():
            assert gzip.decompress(file.read_bytes())==table(rows)
            assert short.read_bytes()==table(checked)
            print("Both generated tables match the archive.")
        else:
            file.write_bytes(gzip.compress(table(rows),mtime=0))
            short.write_bytes(table(checked))
    with gzip.open(file,"rt") as f:
        rows=list(csv.DictReader(f))
    checked=counts(rows)
    assert short.read_bytes()==table(checked)
    print("Verified",len(rows),"observations and",len(checked),"summaries.")
    for mode in ("sine","weather"):
        block=[r for r in checked if r["periods"]==120 and r["future"]==mode]
        for col in ("gradual_split","weather_split","gradual_ready","weather_ready","gradual_continuous"):
            print(mode, col, next((r["amplitude"] for r in block if r[col]>=42),"none"))


if __name__=="__main__":
    assert __debug__
    main()
