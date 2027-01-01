"""Create an immutable local selection manifest before held-out inference.

The hashes are a reproducibility aid, not a third-party preregistration service.
"""
import argparse
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from .io import CONFIG, DATA, OUT, ROOT, NAMES, load, require, write, sha

P=load(CONFIG/"study.json")
LOCK=OUT/"lock.json"


def tracked():
    files=[CONFIG/(name+".json") for name in ("study","routing","cohort","controls","sources","sensitivity","expert_control","continuation","rollover","online")]
    files += [ROOT/"src/transfer"/(name+".py") for name in
              ("io","prepare","windows","tokenize","training","gru","graph","predict","routing","learn","freeze",
               "evaluate","statistics","refresh","sensitivity","serve","development","continuation","validate_development",
               "chronology_audit","rollover","online")]
    files += [ROOT/path for path in ["src/evaluation/beauty_hybrid.py","src/common.py","src/models/beauty_train.py",
              "src/models/beauty_tokenizer.py","src/models/vector_beam.py","src/models/catalog_mask.py",
              "configs/beauty/reference.json"]]
    for domain in NAMES:
        result=OUT/domain
        files += [result/(x+".json") for x in ("catalog","windows","tokenizer","graph","rqvae","rq_selected","rq_history")]
        files += [result/"fits"/f"{name}_{s}.json"
                  for name in ("tiger","sas20","sas50","gru20","gru50") for s in P["seeds"]]
        files += [result/"settings"/f"{name}_{s}.json"
                  for name in ("rrf","gate","sas_rrf","sas_gate") for s in P["seeds"]]
        files += [result/"inference"/f"{family}_{s}_best_tune.json"
                  for family in ("tiger","sasrec") for s in P["seeds"]]
        files += [result/"refresh_fit.json",result/"chronology_audit.json"]
        files += [result/f"continuation_{x}.json" for x in ("constant","cosine")]
    return {str(f.relative_to(ROOT).as_posix()):sha(f) for f in files}


def verify_lock():
    require(LOCK.exists(),"Run python -m src.transfer.freeze --seal before held-out inference")
    lock = load(LOCK)
    files = tracked()
    diff = [k for k in set(lock["files"])|set(files) if lock["files"].get(k)!=files.get(k)]
    require(not diff, f"Selection changed {diff}")
    return lock


def seal():
    from .continuation import check_alignment, C
    from .predict import weights
    from .learn import restore
    from .training import checkpoint_subset, check_repos
    from .graph import subset
    check_repos()
    if LOCK.exists():
        verify_lock()
        print("Existing manifest verified",sha(LOCK))
        return
    traces={}
    for domain in NAMES:
        records={}
        d=OUT/domain
        extra=[load(d/f"continuation_{x}.json") for x in C["schedules"]]
        require(all(a["done"] and len(a["steps"])==C["additional_epochs"] for a in extra),"Incomplete extra runs")
        check_alignment(*extra)
        require(not (d/"heldout").exists(),"Use a new experiment for a new selection")
        for label in ("test","future","late"):
            for key in ("graph","refresh"):
                require(not (DATA/domain/f"{key}_{label}.npz").exists(),"Test-derived ranks already exist")
        require(not any((DATA/domain/"pred").glob("*_test.npz")),"Test predictions already exist")
        require(not any((DATA/domain/"pred").glob("*_future.npz")),"Future predictions already exist")
        require(not any((DATA/domain/"pred").glob("*_late.npz")),"Late predictions already exist")
        require(load(d/"windows.json")["study_sha256"]==sha(CONFIG/"study.json"),"Different temporal protocol")
        require(load(d/"windows.json")["cohort_sha256"]==sha(CONFIG/"cohort.json"),"Different cohort")
        graph=load(d/"graph.json")
        require(graph["study"]==sha(CONFIG/"study.json"),"Different validation choices")
        require(graph["source"]==sha(CONFIG/"sources.json"),"Changed data sources")
        require(graph["matrix"]==sha(DATA/domain/"graph.npz"),"Different graph")
        refresh=load(d/"refresh_fit.json")
        require(refresh["protocol"]==sha(CONFIG/"controls.json") and refresh["sha256"]==sha(DATA/domain/"refresh.npz"),
                "Changed refresh control")
        require(refresh["max_train_timestamp"]<1483228800,"Post-2016 expansion")
        n=load(d/"catalog.json")["users"]
        np.testing.assert_array_equal(np.sort(np.r_[checkpoint_subset(n),subset(n)]),np.arange(n))
        for seed in P["seeds"]:
            row={}
            for family in ("tiger","sasrec","gru"):
                path,name,r=weights(domain,seed,family)
                if family!="gru":
                    require(r["config"]["protocol"]==sha(CONFIG/"study.json"),"Training protocol mismatch")
                require(r["config"]["training_sha256"]==sha(ROOT/"src/transfer"/("gru.py" if family=="gru" else "training.py")),
                        "Training code mismatch")
                row[family]=dict(run=name,epoch=r["best"]["epoch"],checkpoint=sha(path))
            for k in P["save_epochs"]:
                weights(domain,seed,"tiger",f"e{k}")
            for family,tag in (("tiger",""),("sasrec","sas_")):
                gate=restore(domain,seed,family)[1]
                report=load(d/"inference"/f"{family}_{seed}_best_tune.json")
                require(report["checkpoint"]==row[family]["checkpoint"],"Development checkpoint mismatch")
                for part in ("tune","learn","calibrate"):
                    require(sha(DATA/domain/"pred"/f"{family}_{seed}_best_{part}.npz")==report["outputs"][part],
                            "Development predictions changed")
                row[tag+"rrf"]=load(d/"settings"/f"{tag}rrf_{seed}.json")["selected"]
                row[tag+"gate"]=gate["selected"]
            records[str(seed)]=row
        traces[domain]=records
    lock=dict(utc=datetime.now(timezone.utc).isoformat(),files=tracked(),selected=traces,
              limitations="Local manifest created after cohort counts and validation, before outcome evaluation. Beauty 2014 is retrospective.")
    write(LOCK,lock)
    verify_lock()
    print("Frozen",sha(LOCK),lock["utc"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seal",action="store_true")
    if p.parse_args().seal:
        seal()
    else:
        print("Verified",verify_lock()["utc"])
