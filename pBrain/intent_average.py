"""One predetermined within-seed weight average, tested before opening the intent challenge."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import score
from . import intent_bench as trial, intent_select as pick
from .audit import require
from .common import RUNS, encode, read, sha
from .confirm import SEEDS
from .data import tokenizer, freeze
from .event_select import criteria
from .intent_train import V3, RULE

BASE = RUNS/"mqa-intent-average"
PLAN = BASE/"plan.json"
CHOICE = BASE/"selection.json"
BENCH = BASE/"bench"
ARMS = trial.ARMS


def inputs():
    v4 = pick.decision()
    require(v4 == read(trial.CHOICE), "intent selection changed")
    return dict(method="Within each seed, elementwise FP32 midpoint of v3 and v4",
                parents=v4["parents"], updates=v4["weights"], controls=v4["controls"],
                source=sha(Path(__file__)), v4_choice=sha(trial.CHOICE), rule=RULE,
                holdout=v4["challenge_sha256"])


def average():
    import torch
    from .train import load, save
    from .stack import build
    torch.set_num_threads(1)
    plan = inputs()
    require(PLAN.exists() or not (trial.BENCH/"challenge").exists(), "averaging must precede challenge")
    freeze(PLAN,encode(plan))
    for seed in SEEDS:
        stem = f"seed-{seed}/model.pt"
        a,b = [load(folder/stem) for folder in (V3,trial.BASE)]
        require(a.keys()==b.keys() and all(a[k].dtype==b[k].dtype==torch.float32 for k in a),
                "mismatched states")
        weights = {k:(a[k]+b[k])*.5 for k in a}
        build("mqa").load_state_dict(weights,strict=True)
        if not (BASE/stem).exists():
            save(BASE/stem,weights)
        torch.testing.assert_close(load(BASE/stem),weights,rtol=0,atol=0)
    freeze(BASE/"weights.json", encode({str(s):sha(BASE/f"seed-{s}/model.pt") for s in SEEDS}))


def engine():
    runner = trial._runner()
    runner.BENCH = BENCH
    setup = runner.setup

    def bind(cohort, arm, seed, gold, warm):
        folder, original, meta = setup(cohort,arm,seed,gold,warm)
        path = BENCH/cohort/f"{arm}-{seed}"
        if arm=="control":
            original_path = trial.BENCH/cohort/path.name
            require(sha(path/"receipt.json")==sha(original_path/"receipt.json"),"changed reused v2 receipt")
            return path,original,meta
        selected = cohort=="challenge"
        use_parent = selected and not read(CHOICE)["passed"]
        weights = (V3 if use_parent else BASE)/f"seed-{seed}"/"model.pt"
        expected = read(PLAN)["parents"] if use_parent else read(BASE/"weights.json")
        require(sha(weights)==expected[str(seed)],"mismatched export")
        meta.update(model=weights.relative_to(RUNS).as_posix(),weights=sha(weights),
                    model_bytes=weights.stat().st_size,manifest=sha(PLAN),variant="v3" if use_parent else "average",
                    selection=sha(CHOICE) if selected else None, evaluator_extension=sha(Path(__file__)))
        return path,weights,meta

    runner.setup = bind
    return runner


_runner = engine()
cohort_data = _runner.cohort_data
results = _runner.results


def benchmark(name):
    prior = trial.results(name)
    for s in SEEDS:
        key = f"control-{s}"
        old = trial.BENCH/name/key
        require(sha(old/"receipt.json")==prior["receipts"][key], "invalid control")
        for f in (*_runner.FILES,"receipt.json"):
            freeze(BENCH/name/key/f,(old/f).read_bytes())
        if (BENCH/name/f"candidate-{s}/receipt.json").exists():
            continue
        print("Measuring",name,s,flush=True)
        env=dict(os.environ, **dict.fromkeys(_runner.THREADS,"1"), PBRAIN_START=str(perf_counter_ns()))
        subprocess.run([sys.executable,"-B","-m","pBrain.intent_average","--worker",name,str(s)],
                       env=env,check=True)
    record = results(name)
    freeze(BENCH/name/"results.json",encode(record))
    print(name,{k:record[k]["mean"] for k in ("exact_pp","event_pp","false_pp")},flush=True)


def manual(run):
    probes = [g for g in read(V3/"preview-checks.json") if g["model"]=="v3"]
    path = BASE/"preview-checks.json"
    if run and not path.exists():
        import torch
        from .stack import build
        from .train import generate,load
        tok=tokenizer()
        out=[]
        for seed in SEEDS:
            m=build("mqa").eval()
            m.load_state_dict(load(BASE/f"seed-{seed}/model.pt"))
            with torch.inference_mode():
                for g in probes:
                    if g["seed"]==seed:
                        out.append(dict(seed=seed,prompt=g["prompt"],weight=sha(BASE/f"seed-{seed}/model.pt"),
                                        output=generate(m,tok,g["prompt"],m.cache())[0]))
        freeze(path,encode(out))
    hits=0
    for g,p in zip(probes,read(path),strict=True):
        require(p["seed"]==g["seed"] and p["prompt"]==g["prompt"] and
                p["weight"]==sha(BASE/f"seed-{p['seed']}/model.pt"),"invalid preview")
        hits+=score.assess(dict(target=g["expected"]),p["output"])["exact"]
    return hits


def decision(run=False):
    require(inputs()==read(PLAN),"changed plan")
    sets={k:results(k) for k in trial.KNOWN}
    checks=criteria(sets["val"],sets["stress"])
    hits=manual(run)
    checks["previews"]=hits==9
    for name,d in sets.items():
        parent=read(V3/f"bench/{name}/results.json")
        def change(key):
            return sum(r[key] for r in d["records"] if r["arm"]=="candidate")-sum(
                r[key] for r in parent["records"] if r["arm"]=="candidate")
        checks[name+"_vs_v3"]=100*change("exact") >= -3*d["n"]
        if name=="stress":
            checks["stress_false_v3"]=change("false")<=0
    passed=all(checks.values())
    return dict(selected="average" if passed else "v3", passed=passed,checks=checks,
                weights=read(BASE/"weights.json") if passed else read(PLAN)["parents"],
                averages=read(BASE/"weights.json"),controls=read(PLAN)["controls"],manifest=sha(PLAN),
                preview_exact=hits,previews=sha(BASE/"preview-checks.json"),rule=RULE,
                results={n:sha(BENCH/n/"results.json") for n in sets},
                challenge_sha256=sha(pick.HOLDOUT),default_seed=17)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--challenge",action="store_true")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--worker",nargs=2,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        name,seed=args.worker
        _runner.worker(name,"candidate",int(seed))
    else:
        BASE.mkdir(exist_ok=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.resume:
                average()
                for cohort in trial.KNOWN:
                    benchmark(cohort)
                choice=decision(True)
                freeze(CHOICE,encode(choice))
                print(choice["selected"],choice["checks"],choice["preview_exact"],flush=True)
            else:
                require(read(CHOICE)==decision(),"changed selection")
                if args.challenge:
                    benchmark("challenge")
                else:
                    for name in _runner.COHORTS:
                        require(results(name)==read(BENCH/name/"results.json"),"changed results")
                    print("All matched results verified")

