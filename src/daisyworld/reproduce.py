"""Replay both founding treatments, compare histories and redraw supporting plots."""
import argparse
import gzip
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from tables import compare

HERE = Path(__file__).resolve().parent


def run(script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, HERE/script, *map(str,args)], check=True)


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
    # The independent study scripts check the numbers they plot. Some of
    # their files share names with print figures but have different panels.
    with tempfile.TemporaryDirectory(dir=base) as temp:
        scratch = Path(temp)
        run("figures.py","--data",primary,"--stats",base/"gray_results","--out",scratch)
        run(studies/"draw.py","profiles","feedback","--out",scratch)
        run(project/"experiments/levels/draw.py","--out",scratch)
        temperature=project/"experiments/temperature"
        run(temperature/"check.py")
        if not args.analysis_only:
            run(temperature/"optimum.py")
        run(temperature/"draw.py","--out",scratch)
        recovery=project/"experiments/recovery"
        run(recovery/"check.py")
        run(recovery/"draw.py","--out",scratch)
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
        run(regions/"draw.py","--data",regional_data,"--organization",organization,"--out",scratch)
        training=project/"experiments/training"
        run(training/"pilot.py")
        run(training/"analysis.py")
        run(training/"entropies.py")
        run(training/"continuity.py")
        run(training/"draw.py","--out",scratch)
        run(training/"draw_tasks.py","--out",scratch)
        mutation=project/"experiments/modifier"
        run(mutation/"draw_split.py","--out",scratch)
        run(project/"experiments/plateaus/draw.py","--out",scratch)
        disconnection=project/"experiments/disconnection"
        run(disconnection/"check.py")
        run(disconnection/"draw.py","--out",scratch)
        run(disconnection/"response_cycle.py","--out",scratch)
        # Keep diagnostic plots separate from the article, even where basenames coincide.
        reference = project / "experiments/figures/diagnostics"
        diagnostics = base / "diagnostics"
        diagnostics.mkdir()
        artwork = {
            "rules.pdf": HERE.parent/"tools/print_rules.py",
            "gaia.pdf": project/"experiments/studies/gaia_agent/build.py",
        }
        for p in sorted(reference.glob("*.pdf")):
            dest = diagnostics / p.name
            if p.name not in artwork:
                shutil.copyfile(scratch / p.name, dest)
            elif args.redraw_artwork:
                subprocess.run([sys.executable, artwork[p.name], dest], check=True, cwd=project)
            else:
                print(f"Using archived {p.name}. Use --redraw-artwork to rebuild both diagrams.")
                shutil.copyfile(p, dest)
    print("Finished verification.")


if __name__=="__main__":
    main()
