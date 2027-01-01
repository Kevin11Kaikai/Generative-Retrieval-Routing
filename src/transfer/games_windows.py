"""Construct a separate, fully chronological Video Games experiment after the original lock."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
from .io import CONFIG, load, write, store, read, sha, raw, require
from .games_fit import D, BASE, DEST, F, SEALED, setup
from .windows import DAY, events, choose, utc

PERIODS={k:(utc(lo),utc(hi)) for k,(lo,hi) in F["windows"].items()}


def reconstruct(log,lo,hi,n):
    """A second, deliberately simple next-day construction without reusing choose()."""
    for t,i in sorted(dict.fromkeys(log),key=lambda z:z[0]):
        if not lo<=t<hi:
            continue
        previous=sorted({r:None for r in log if r[0]<t and r[1]<n},key=lambda z:z[0])
        if previous:
            return ([j for _,j in previous[-20:]],i,t,[k for k,_ in previous[-20:]],len(previous))
    return None


def align():
    g=read(BASE/"refresh.npz")
    n=int(g["n"])
    lookup={str(v):i for i,v in enumerate(g["items"])}
    require(list(lookup)[:n]==load(BASE/"catalog.json")["asins"],"Old item mapping")
    limit=len(lookup)
    src=[raw("Video_Games.csv")]
    known=set()
    for count,(item,u,t) in enumerate(events(src),1):
        if t<PERIODS["final"][1] and lookup.get(item,limit)<n:
            known.add(u)
    require(count==F["rating_rows"],"Unexpected 2018 release")
    logs=defaultdict(list)
    for item,u,t in events(src):
        if u in known and t<PERIODS["final"][1]:
            logs[u].append((t,lookup.setdefault(item,len(lookup))))
    # Exclude unseen products as historical inputs. Preserve the first target even when unknown.
    windows={k:[] for k in PERIODS}
    for user,log in logs.items():
        ordered=sorted(dict.fromkeys(log),key=lambda z:z[0])
        simple=[(t,i if i<n else -1) for t,i in ordered]
        chosen=choose(simple,PERIODS)
        if not chosen:
            continue
        anon=int.from_bytes(sha256(("games/"+user).encode("utf8")).digest()[:8],"little")
        for k,(hist,y,stamp,dates,total) in chosen.items():
            target=next(i for t,i in ordered if t==stamp)
            require(y==(target if target<n else -1),"First target on day")
            windows[k].append((hist,target,stamp,dates,total,anon,user))
    info=dict(n_raw=count,n_items=n,expanded_size=limit,windows={},config=sha(CONFIG/"games.json"))
    rng=np.random.default_rng(F["audit_seed"])
    for key,rows in windows.items():
        lo,hi=PERIODS[key]
        for j in rng.choice(len(rows),512,replace=False):
            row=rows[j]
            check=reconstruct(logs[row[-1]],lo,hi,n)
            require(check==row[:5],"Request did not reproduce")
        size=len(rows)
        x=np.zeros((size,20),np.int32)
        ts=np.zeros_like(x)
        for j,(hist,_,_,dates,*other) in enumerate(rows):
            x[j,:len(hist)]=np.asarray(hist)+1
            ts[j,:len(dates)]=dates
        target,stamps,total=[np.asarray([r[i] for r in rows],np.int32) for i in (1,2,4)]
        uid=np.asarray([r[5] for r in rows],np.uint64)
        require(len(np.unique(uid))==len(uid),"Duplicate reviewers")
        require((ts.max(axis=1)<stamps).all() and (lo<=stamps).all() and (stamps<hi).all(),"Date boundary")
        require(np.all((x>0).sum(axis=1)==np.minimum(total,20)),"History length")
        dest=BASE/f"{key}.npz"
        store(dest,x=x,y=np.where(target<n,target,-1),expanded=np.where(target<limit,target,-1),
              user=uid,days=stamps//DAY,history_days=ts//DAY,total=total)
        summary=dict(n=size,mapped=int((target<n).sum()),expanded=int((target<limit).sum()),
                     one_prior=int((total==1).sum()),audited=512,sha256=sha(dest),dates=F["windows"][key])
        info["windows"][key]=summary
        print("Games cohort",key,summary,flush=True)
    write(DEST/"windows.json",info)


def build():
    from .graph import choose_graph, cache
    from .refresh import fit
    setup()
    require(not SEALED.exists(),"Already sealed")
    choose_graph(D)
    cache(D,"tune")
    fit(D)
    align()


if __name__=="__main__":
    build()
