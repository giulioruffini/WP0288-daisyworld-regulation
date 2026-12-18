"""Lossless tables for each period, amplitude, switch and ancestry."""
import argparse
import csv
import gzip
import io
from pathlib import Path
import numpy as np
from switch_period import HERE, settings, seeds, SPECIAL, LONG
from history_control import ARMS
from fine import settings as refinements

DATA=HERE/"data"
PHASE=HERE.parents[1]/"src/daisyworld/data/phase/seasonal_map.npz"
METRICS="fraction valley pol alt sd albedo_amp temp_amp fixed_amp rmse fixed_rmse gain end_pol end_sd end_mean".split()
COUNTS="survived uninterrupted sustained final_split gray".split()
BASE=["prior","amplitude","period","elapsed"]


def read(file):
    with (gzip.open(file,"rt") if file.suffix==".gz" else file.open()) as f:
        return list(csv.DictReader(f))


def write(file,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=keys,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text=buffer.getvalue().encode()
    if file.suffix==".gz":
        with file.open("wb") as fileobj:
            with gzip.GzipFile(fileobj=fileobj,mode="wb",filename="",mtime=0) as g:
                g.write(text)
    else:
        file.write_bytes(text)


def load(dirpath,pattern,expected):
    files=sorted(dirpath.glob(pattern))
    assert len(files)==expected,(pattern,len(files),expected)
    return [r for f in files for r in read(f)]


def group_by(rows,keys):
    groups={}
    for row in rows:
        key=tuple(row[k] for k in keys)
        groups.setdefault(key,[]).append(row)
    return groups


def summarize(rows,extra=()):
    keys=BASE+list(extra)
    groups=group_by(rows,keys)
    ids={q:sorted(seeds(q)) for q in (30,60)}
    result=[]
    for group,block in groups.items():
        table=dict(zip(keys,group))
        prior=int(table["prior"])
        assert sorted(int(r["seed"]) for r in block)==ids[prior]
        table["n"]=len(block)
        for k in COUNTS:
            table[k]=sum(int(r[k]) for r in block)
        table["failed"]=table["n"]-table["survived"]
        table["other"]=table["survived"]-table["final_split"]-table["gray"]
        assert table["other"]>=0
        complete=[r.copy() for r in block if int(r["survived"])]
        for row in block:
            survived=int(row["survived"])
            assert survived==(int(row["steps"])==int(row["elapsed"]))
            assert int(row["uninterrupted"])<=int(row["sustained"])<=int(row["final_split"])<=survived
            if survived:
                assert int(row["sustained"])==(float(row["fraction"])==1)
                assert 0<=float(row["pol"])<=2*float(row["sd"])+1.e-10<=1+1.e-9
            else:
                assert not row.get("pol")
        for r in complete:
            if float(r["fixed_amp"])>0:
                r["gain"]=float(r["temp_amp"])/float(r["fixed_amp"])
        table["split_exposure"]=sum(float(r["fraction"]) for r in complete)/len(block)
        table["polarized_yield"]=sum(float(r["pol"]) for r in complete)/len(block)
        for k in METRICS:
            values=[float(r[k]) for r in complete if k in r]
            if values:
                q10,med,q90=np.quantile(values,[.1,.5,.9])
                table.update({k:med,k+"_10":q10,k+"_90":q90})
        result.append(table)
    return sorted(result,key=lambda r:tuple([float(r[k]) for k in BASE]+[r[k] for k in extra]))


def acquisition():
    with np.load(PHASE) as z:
        return [dict(mutation=m,amplitude=a,period=p,n=40,
                     split=z["split"][i,j,k],failed=z["failed"][i,j,k])
                for i,m in enumerate(z["mut"])
                for j,a in enumerate(z["amps"])
                for k,p in enumerate(z["periods"])]


def run(stage,folder,mode):
    folder.mkdir(exist_ok=True,parents=True)
    if mode in ("short","all","complete"):
        source=load(stage/"raw","from*.csv",sum(len(settings(q)) for q in (30,60)))
        if mode in ("all","complete"):
            source+=load(stage/"raw","extend*.csv",1+2*len(SPECIAL))
        write(folder/"switch.csv.gz",source)
        controls=load(stage/"controls","control*.csv",2*len(SPECIAL))
        write(folder/"control.csv.gz",controls)
        if mode=="complete":
            fine=load(stage/"fine","fine*.csv",len(list(refinements())))
            write(folder/"fine.csv.gz",fine)
    source=read(folder/"switch.csv.gz")
    controls=read(folder/"control.csv.gz")
    stats=summarize(source)
    matched=summarize(controls,("arm",))
    assert len(matched)==len(ARMS)*2*len(SPECIAL)
    expected={(q,m,p,3600) for q in (30,60) for m,p in settings(q)}
    if mode!="short":
        expected|={(30,m,p,LONG) for m,p in [(0,0)]+[(m,p) for p in SPECIAL for m in (360,630)]}
    assert {(int(r["prior"]),round(1000*float(r["amplitude"])),int(r["period"]),int(r["elapsed"])) for r in stats}==expected
    write(folder/"response.csv",stats)
    write(folder/"matched.csv",matched)
    write(folder/"acquisition.csv",acquisition())
    print(len(source),"paired continuations,",len(controls),"history controls,",len(stats),"response cells.")
    if mode in ("complete","tables"):
        fine=read(folder/"fine.csv.gz")
        checks=summarize(fine,("gradual","quarters"))
        assert len(checks)==len(list(refinements()))
        lookup={tuple(r[k] for k in BASE+["seed"]):r for r in source}
        n=0
        for r in fine:
            ref=lookup.get(tuple(r[k] for k in BASE+["seed"]))
            if r["gradual"]=="0" and r["quarters"]=="0" and ref:
                assert all(ref[k]==r[k] for k in ref)
                n+=1
        assert n==83*2+98
        write(folder/"shorter.csv",checks)
        print(len(fine),"refinements,",n,"repeated histories reproduced.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",type=Path,nargs="?",default=Path("."))
    ap.add_argument("--out",type=Path,default=DATA)
    ap.add_argument("--mode",choices=("short","all","complete","tables"),default="tables")
    args=ap.parse_args()
    run(args.stage,args.out,args.mode)
