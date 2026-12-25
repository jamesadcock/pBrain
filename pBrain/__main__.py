import argparse
import sys

if sys.argv[1:2] == ["pretrain"]:
    from .pretrain import main
    main(sys.argv[2:])
    raise SystemExit(0)

from .common import REGISTRY, doctor

parser = argparse.ArgumentParser(prog="pBrain")
commands = parser.add_subparsers(dest="action", required=True)
commands.add_parser("pretrain", help="prepare, pilot and manage local MQA pretraining")
commands.add_parser("doctor")
commands.add_parser("prepare")
commands.add_parser("check").add_argument("--model", choices=REGISTRY, required=True)
commands.add_parser("memorise")
commands.add_parser("pilot").add_argument(
    "--device", choices=["cpu", "mps"], required=True
)
commands.add_parser("smoke")
run = commands.add_parser("run")
run.add_argument("--model", choices=REGISTRY, required=True)
run.add_argument("--profile", choices=["screen"], required=True)
run.add_argument("--seed", type=int, choices=[17], required=True)
run.add_argument("--device", choices=["cpu", "mps"], required=True)
run.add_argument("--resume", action="store_true")
run.add_argument("--dry-run", action="store_true")
run.add_argument("--microbatch", type=int, choices=[1, 2, 4, 8], default=8)
comparison = commands.add_parser("compare")
comparison.add_argument("--profile", choices=["screen", "confirm"], required=True)
comparison.add_argument("--device", choices=["cpu", "mps"], default="mps")
queue = commands.add_parser("suite")
queue.add_argument("--profile", choices=["screen", "confirm"], required=True)
queue.add_argument("--device", choices=["cpu", "mps"], default="mps")
queue.add_argument("--dry-run", action="store_true")
queue.add_argument(
    "--resume", action="store_true", help="verify and reuse completed stages (default)"
)
commands.add_parser("final-eval")
args = parser.parse_args()
if args.action == "doctor":
    doctor()
elif args.action == "prepare":
    from .data import prepare

    prepare()
elif args.action == "check":
    if args.model == "dense":
        from .model import check

        check()
    else:
        from .checks import check

        check(args.model)
elif args.action == "memorise":
    from .train import memorise

    memorise()
elif args.action == "pilot":
    from .train import pilot

    pilot(args.device)
elif args.action in ("smoke", "run"):
    from .pipeline import pipeline

    if args.action == "smoke":
        pipeline(debug=True, resume=True)
    else:
        pipeline(
            args.device,
            args.resume,
            args.dry_run,
            micro=args.microbatch,
            model=args.model,
        )
elif args.action == "final-eval":
    from .confirm import exclusive, final_eval

    exclusive(final_eval)
elif args.action == "suite" and args.profile == "confirm":
    from .confirm import exclusive, suite

    if args.device != "mps":
        parser.error("confirmation requires the screen MPS cohort")
    exclusive(lambda: suite(args.dry_run, args.resume))
elif args.action == "compare" and args.profile == "confirm":
    from .confirmed import report

    report()
elif args.action == "compare":
    from .screen import compare

    compare(args.device)
elif args.action == "suite":
    from .suite import suite

    suite(args.device, args.dry_run)
