"""Opt-in single GPU LoRA continuation. No resume, no overwrite."""
import argparse, dataclasses, functools, json, os, shutil
from pathlib import Path
import jax
import numpy as np
import pipeline as p
import trainer as tr
from adapter import build

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--lag",type=int,default=0)
    ap.add_argument("--labels",type=Path)
    ap.add_argument("--repo",default=p.TRAIN)
    ap.add_argument("--steps",type=int,default=100)
    ap.add_argument("--train-to",type=Path)
    a=ap.parse_args()
    if not (a.labels or a.lag) or a.steps<1 or a.repo=="local/so101_val":
        ap.error("choose --labels or --lag with a training split and positive steps")
    ck=Path(os.environ["CKPT"]).resolve()
    labels=json.loads(a.labels.read_text()) if a.labels else None
    c=p.config()
    c=dataclasses.replace(c,data=dataclasses.replace(c.data,repo_id=a.repo),
         weight_loader=p.weight_loaders.CheckpointWeightLoader(str(ck/"params")),
         num_train_steps=a.steps)
    train=tr.Stream(c)
    train.ds=build(c,labels=labels,lag=a.lag,dropout=.3)
    vc=p.config("val")
    val=tr.Stream(vc)
    lengths=[json.loads(r)["length"] for r in
             (p.ROOT/"datasets/local/so101_val/meta/episodes.jsonl").read_text().splitlines()]
    val.ds=build(vc,labels=[["positive"]*n for n in lengths] if labels else None,lag=a.lag)
    if len(train.ds)<c.batch_size:
        raise ValueError("training split too small")
    for stream in (train,val):
        obs,act=stream.batch(np.arange(c.batch_size)+min(a.lag,len(stream.ds)-c.batch_size))
        print(len(stream.ds),obs.state.shape,act.shape)
        assert np.isfinite(act).all()
    if not a.train_to:
        print("Dry run only")
        return
    root=a.train_to.resolve()
    if jax.default_backend()!="gpu" or jax.device_count()!=1 or root.is_relative_to(ck.parent):
        raise RuntimeError("select one GPU and a separate output directory")
    root.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(root).free<10*1024**3:
        raise RuntimeError("need 10 GiB free")
    tr.atomic(root/"run.json",dict(source=str(ck),repo=a.repo,lag=a.lag,steps=a.steps,
                                   labels=str(a.labels),seed=c.seed))
    mesh=tr.train.sharding.make_mesh(1)
    key,init=jax.random.split(jax.random.key(c.seed))
    state,_=tr.train.init_train_state(c,init,mesh,resume=False)
    update=jax.jit(functools.partial(tr.train.train_step,c),donate_argnums=(1,))
    with tr.manager(root) as mgr,tr.train.sharding.set_mesh(mesh):
        for i in range(a.steps):
            state,info=update(key,state,train.batch(train.indices(i)))
            metrics={k:float(v) for k,v in info.items()}
            if not np.isfinite(list(metrics.values())).all():
                raise FloatingPointError(metrics)
            if i%10==0:
                print(i+1,metrics)
        scores=tr.score(state,val,jax.jit(tr.loss),c.seed)
        tr.record(root,mgr,state,train,scores,[])
if __name__=="__main__":
    main()
