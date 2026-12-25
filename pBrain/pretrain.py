"""Local MQA pretraining. Only 'start' and 'resume' can launch a full run."""
import argparse
import os
import subprocess
import sys

from . import pretrain_data as data


def main(argv=None):
    parser=argparse.ArgumentParser(prog="pBrain pretrain",description=__doc__)
    modes=parser.add_subparsers(dest="command",required=True)
    for mode in ("prepare","verify","status","stop","probe","pilot","start","resume","evaluate","generate"):
        sub=modes.add_parser(mode)
        if mode in ("probe","pilot","start","resume"):
            sub.add_argument("--microbatch",type=int,choices=[10,5,2,1],default=10)
        if mode in ("start","resume"):
            sub.add_argument("--foreground",action="store_true",help="keep this terminal attached")
        if mode in ("evaluate","generate"):
            sub.add_argument("--pilot",action="store_true",help="use only the disposable pilot")
        if mode=="evaluate":
            sub.add_argument("--checkpoint",choices=["latest","best","final"],default="latest")
        if mode=="generate":
            sub.add_argument("prompt")
            sub.add_argument("--count",type=int,default=32)
    args=parser.parse_args(argv)
    if args.command=="prepare":
        data.prepare()
        return
    if args.command=="verify":
        m=data.verify(audit=True)
        print("Full data audit passed",data.sha(data.MANIFEST),{k:s["targets"] for k,s in m["shards"].items()})
        return
    import torch
    from . import pretrain_runtime as rt
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.command=="probe":
        rt.probe(args.microbatch)
    elif args.command=="pilot":
        subprocess.run([sys.executable,"-B","-m","pBrain.pretrain","probe",
                        "--microbatch",str(args.microbatch)],check=True)
        rt.pilot(args.microbatch)
    elif args.command=="generate":
        model,tok=rt.bundle.load_export((rt.PILOT if args.pilot else rt.RUN)/"export")
        print(rt.bundle.generate(model,tok,args.prompt,args.count))
    else:
        from . import pretrain_run
        pretrain_run.dispatch(args)


if __name__=="__main__":
    main()

