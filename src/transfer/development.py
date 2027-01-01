"""Run a fixed list of already-trained development experiments. No held-out requests."""
import argparse
from .freeze import LOCK
from .io import NAMES, OUT, require
from .learn import fit_one, restore
from .predict import P, choose, run, check_repos, policy_tag


def prepare(domain,seed):
    # Refuse incomplete fits before starting GPU work.
    for family in ("tiger","sasrec","gru"):
        choose(domain,seed,family)
    run(domain,seed,"development")
    for family in ("tiger","sasrec"):
        summary=OUT/domain/"settings"/f"{policy_tag(family)}gate_{seed}.json"
        if summary.exists():
            restore(domain,seed,family)
            print("Verified prior development",domain,seed,family,flush=True)
        else:
            fit_one(domain,seed,family)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--domains",nargs="+",default=list(NAMES),choices=NAMES)
    parser.add_argument("--seeds",nargs="+",default=P["seeds"],type=int)
    args=parser.parse_args()
    require(not LOCK.exists(),"Cannot refit a sealed study")
    check_repos()
    for seed in args.seeds:
        for category in args.domains:
            prepare(category,seed)
