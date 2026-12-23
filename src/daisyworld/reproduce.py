"""Replay both founding treatments, compare archives and rebuild all figures."""
import argparse
import gzip
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import tables

HERE = Path(__file__).resolve().parent


def run(script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, HERE/script, *map(str,args)], check=True)


def compare(original, fresh):
    if original.suffix == ".npz":
        with np.load(original) as a, np.load(fresh) as b:
            assert set(a.files)==set(b.files), original.name
            for key in a.files:
                if a[key].dtype.kind == "f":
                    np.testing.assert_allclose(b[key],a[key],rtol=tables.TOLERANCE,atol=tables.TOLERANCE,strict=True,err_msg=key)
                else:
                    np.testing.assert_array_equal(a[key],b[key],strict=True,err_msg=key)
    elif original.suffix == ".gz":
        assert gzip.decompress(original.read_bytes())==gzip.decompress(fresh.read_bytes())
    elif original.suffix in (".csv", ".json"):
        tables.check(original, fresh)
        return
    else:
        assert original.read_bytes()==fresh.read_bytes(), str(original)
    print("Verified", original.relative_to(HERE.parents[1]), flush=True)


def finish(data, results, original, stats, workers, identical=False):
    run("rechallenge.py",data/"rechallenge.csv","--data",data,*workers)
    if identical:
        run("response_times.py",data/"response_times.csv","--data",data,*workers)
        run("learning.py",data/"learning.csv","--data",data,*workers)
    run("contrast.py",data/"contrast.csv","--data",data,*workers)
    run("analyze.py",results,"--data",data)
    for expected, dest in ((original,data),(stats,results)):
        for path in sorted(expected.iterdir()):
            if path.is_file() and not path.name.startswith("."):
                if not identical and path.name.startswith("founders"):
                    continue
                compare(path,dest/path.name)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--analysis-only",action="store_true")
    parser.add_argument("--redraw-artwork", "--redraw-rules", action="store_true",
                        help="Rebuild and check both diagrams with the local print toolchain.")
    args=parser.parse_args()
    base=args.out.resolve()
    base.mkdir(exist_ok=False,parents=True)
    workers=["--workers",str(args.workers)]
    primary=HERE/"data/gray"
    secondary=HERE/"data"
    if not args.analysis_only:
        secondary=base/"narrow"
        run("ordering.py",base/"ordering",*workers)
        for name in ("histories.csv", "tests.csv"):
            compare(HERE/"data"/"ordering"/name,base/"ordering"/name)
        run("switch.py",secondary,*workers)
        with (secondary/"trace.csv").open("rb") as f,gzip.open(secondary/"trace.csv.gz","wb") as g:
            shutil.copyfileobj(f,g)
        run("binary.py",base/"binary","--data",secondary,*workers)
        for f in (base/"binary").glob("binary.*"):
            shutil.copy2(f,secondary)
        finish(secondary,base/"narrow_results",HERE/"data",HERE/"results",workers)
        run("founders.py",base/"founders","--data",secondary,*workers)
        for name in ("founders.csv","founders.npz"):
            compare(HERE/"data"/name,base/"founders"/name)
        primary=base/"gray"
        run("gray.py",primary,"--data",base/"founders",*workers)
        run("growth.py",primary/"growth.npz","--data",primary,*workers)
        run("binary.py",base/"identical_binary","--data",base/"founders","--identical",*workers)
        for f in (base/"identical_binary").glob("binary.*"):
            shutil.copy2(f,primary)
        finish(primary,base/"gray_results",HERE/"data/gray",HERE/"results/gray",workers,True)
    else:
        for folder, dest, results in ((primary,base/"gray_results",HERE/"results/gray"),
                                      (secondary,base/"narrow_results",HERE/"results")):
            run("analyze.py",dest,"--data",folder)
            for path in results.iterdir():
                if path.is_file() and not path.name.startswith("."):
                    compare(path,dest/path.name)
    project=HERE.parents[1]
    run(project/"experiments/paired/verify.py")
    run(project/"experiments/learning/check.py")
    run(project/"experiments/modifier/summary.py")
    studies=project/"experiments/controls"
    run(studies/"samples.py","--check",HERE/"inputs/figure_samples.npz")
    run("figures.py","--data",primary,"--stats",base/"gray_results","--out",base/"figures")
    run(studies/"draw.py","profiles","feedback","--out",base/"figures")
    run(project/"experiments/levels/draw.py","--out",base/"figures")
    temperature=project/"experiments/temperature"
    run(temperature/"check.py")
    if not args.analysis_only:
        run(temperature/"optimum.py")
    run(temperature/"draw.py","--out",base/"figures")
    recovery=project/"experiments/recovery"
    run(recovery/"check.py")
    run(recovery/"draw.py","--out",base/"figures")
    regions=project/"experiments/regions"
    regional_data=regions/"data"
    if not args.analysis_only:
        regional_data=base/"regions"
        run(regions/"run.py",regional_data,*workers)
        run(regions/"score.py",regional_data,"--out",regional_data/"scores.csv")
        for path in sorted((regions/"data").glob("*.csv")):
            compare(path,regional_data/path.name)
    run(regions/"check.py",regional_data)
    organization=regions/"organization.csv" if args.analysis_only else base/"organization.csv"
    run(regions/"organization.py", *([] if args.analysis_only else ["--replay",organization,*workers]))
    run(regions/"draw.py","--data",regional_data,"--organization",organization,"--out",base/"figures")
    training=project/"experiments/training"
    run(training/"pilot.py")
    run(training/"analysis.py")
    run(training/"entropies.py")
    run(training/"continuity.py")
    run(training/"draw.py","--out",base/"figures")
    run(training/"draw_tasks.py","--out",base/"figures")
    mutation=project/"experiments/modifier"
    run(mutation/"draw_split.py","--out",base/"figures")
    run(project/"experiments/plateaus/draw.py","--out",base/"figures")
    disconnection=project/"experiments/disconnection"
    run(disconnection/"check.py")
    run(disconnection/"draw.py","--out",base/"figures")
    run(disconnection/"response_cycle.py","--out",base/"figures")
    diagrams = {
        "rules.pdf": HERE.parent/"tools/print_rules.py",
        "gaia.pdf": project/"experiments/studies/gaia_agent/build.py",
    }
    for name, script in diagrams.items():
        dest = base/"figures"/name
        if args.redraw_artwork:
            subprocess.run([sys.executable, script, dest], check=True, cwd=project)
        else:
            print(f"Using archived {name}. Use --redraw-artwork to rebuild both diagrams.")
            shutil.copyfile(HERE.parents[1]/"figures"/name, dest)
    for p in sorted((HERE.parents[1]/"figures").glob("*.pdf")):
        result=base/"figures"/p.name
        if not result.is_file():
            raise FileNotFoundError(f"Missing figure in replay: {result}")
        status="byte identical" if p.read_bytes()==result.read_bytes() else "rendered"
        print(p.name,status)
    print("Finished verification.")


if __name__=="__main__":
    main()
