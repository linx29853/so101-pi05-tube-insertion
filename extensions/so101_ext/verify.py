"""Check actual validation inputs, shapes, and optionally run one numerical inference."""
import argparse,os,json
from pathlib import Path
import numpy as np
import jax,tensorstore as ts
from flax import nnx
from flax.traverse_util import flatten_dict
from openpi.models import model
from openpi.shared import nnx_utils
from adapter import build,Extended,dl,T
from memory import SLOT
import pipeline as p

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--infer",action="store_true")
    args=parser.parse_args()
    ck=Path(os.environ["CKPT"])
    stats="local/so101_train/norm_stats.json"
    assert (ck/"assets"/stats).read_bytes()==(p.ROOT/"assets/pi05_so101_lora"/stats).read_bytes()
    ds=build(p.config("val"))
    meta=p.ROOT/"datasets/local/so101_val/meta/episodes.jsonl"
    lens=[json.loads(line)["length"] for line in meta.read_text().splitlines()]
    original=dl.transform_dataset(ds.raw,ds.data)
    # Synthetic conditions are test fixtures only, never written to the dataset.
    ext=Extended(ds.raw,ds.data,[["positive"]*l for l in lens],lag=15)
    for offset in np.cumsum([0]+lens[:-1]):
        i=int(offset)+15
        x=ds[i]
        jax.tree.map(np.testing.assert_array_equal,x,original[i])
        y=ext[i]
        assert not ext[i-15]["image_mask"][SLOT] and y["image_mask"][SLOT]
        np.testing.assert_array_equal(y["image"][SLOT],ds[i-15]["image"]["base_0_rgb"])
        assert not np.array_equal(x["tokenized_prompt"],y["tokenized_prompt"])
        np.testing.assert_array_equal(x["actions"],y["actions"])
    print("verified episodes",len(lens),"frames in split",sum(lens))
    batch=jax.device_put(dl._collate_fn([ds[15]]))
    obs=model.Observation.from_dict(batch)
    def trace():
        m=p.MODEL.create(jax.random.key(42))
        return nnx.state(m).to_pure_dict(),m.sample_actions(jax.random.key(1),obs)
    params,out=jax.eval_shape(trace)
    db=dict(driver="ocdbt",base=(ck/"params").as_uri()+"/")
    for k,v in flatten_dict(params,sep=".").items():
        t=ts.open(dict(driver="zarr",kvstore=db,path="params."+k+".value"),open=True).result()
        assert t.shape==v.shape,k
    print("checkpoint tensors",len(flatten_dict(params)),"abstract output",out)
    decode=T.compose([T.Unnormalize(ds.data.norm_stats,use_quantiles=True),
                          *ds.data.data_transforms.outputs])
    def absolute(a):
        return decode(dict(state=np.array(batch["state"][0]),actions=np.array(a[0])))["actions"]
    reference=np.array(ds.raw[15]["action"])
    np.testing.assert_allclose(absolute(batch["actions"]),reference,atol=0.002)
    print("6-axis action roundtrip OK")
    if args.infer:
        if jax.default_backend()!="gpu":
            raise RuntimeError("GPU required for this runner's numerical test")
        policy=p.MODEL.load(model.restore_params(ck/"params"),remove_extra_params=False)
        pred=nnx_utils.module_jit(policy.sample_actions)(jax.random.key(1),obs)
        actual,target=absolute(pred),absolute(batch["actions"])
        assert actual.shape==(50,6) and np.isfinite(actual).all()
        print("episode 0 frame 15, per-axis MAE",np.mean(abs(actual-target),axis=0))
        print("first prediction",actual[0])
if __name__=="__main__":
    main()
