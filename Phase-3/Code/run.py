"""Run the phase 3 benchmark in a fresh, isolated directory."""
import os, sys, subprocess, argparse, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["all","prepare","metadata","fusion","text","evaluate"])
    parser.add_argument("--work",type=Path,default=HERE.parents[1]/"data"/"phase3")
    args = parser.parse_args()
    work = args.work.resolve()
    def execute(script, *extra):
        subprocess.run([sys.executable,"-B",str(HERE/(script+".py")),*extra],cwd=work,env=dict(os.environ,PYTHONHASHSEED="619"),check=True)
    if args.stage in ("prepare","all"):
        work.mkdir(parents=True,exist_ok=False)
        for name in ("ref.csv","ref.json"):
            shutil.copyfile(HERE/name,work/name)
        for step in ("scan2","data","split","inventory","screen"):
            execute(step)
        execute("matrix","word")
        (work/"ready").touch()
    if args.stage!="evaluate" and not (work/"ready").is_file():
        parser.error("Run prepare first in a new work directory.")
    for stage,scripts in [("metadata",["metadata"]),("fusion",["fusion","fusion_metrics"]),("text",["train","evaluate"]),("evaluate",["evaluate"])]:
        if stage==args.stage or (args.stage=="all" and stage!="evaluate"):
            for name in scripts:
                execute(name)
            target=work/stage
            target.mkdir(exist_ok=True)
            for name in ("summary","classes","folds","confusion"):
                shutil.copyfile(work/(name+".csv"),target/(name+".csv"))

if __name__=="__main__":
    main()
