"""OpenPI dataset compatible with trainer.Stream.ds. No robot I/O."""
import numpy as np
from openpi import transforms as T
from openpi.training import data_loader as dl
from memory import inject
from recap import condition

class Extended:
    def __init__(self, raw, data, labels=None, lag=0, dropout=0., seed=42):
        if lag<0 or not 0<=dropout<=1:
            raise ValueError("invalid lag or dropout")
        self.raw,self.data,self.labels=raw,data,labels
        self.lag,self.dropout,self.rng=lag,dropout,np.random.default_rng(seed)
        self.prepare=T.compose([*data.repack_transforms.inputs,*data.data_transforms.inputs])
        self.finish=T.compose([T.Normalize(data.norm_stats,use_quantiles=data.use_quantile_norm),
                               *data.model_transforms.inputs])
        if labels is not None:
            lengths=[len(row) for row in labels]
            if sum(lengths)!=len(raw) or not all(lengths):
                raise ValueError("label count mismatch")
            self.starts=np.cumsum([0]+lengths[:-1])

    def __len__(self):
        return len(self.raw)

    def __getitem__(self,i):
        row=self.raw[i]
        ep,frame=int(row["episode_index"]),int(row["frame_index"])
        x=self.prepare(row)
        if self.labels is not None:
            if ep<0 or frame<0 or ep>=len(self.labels) or self.starts[ep]+frame!=i:
                raise ValueError("labels and dataset out of order")
            x["prompt"]=condition(x["prompt"],self.labels[ep][frame],self.dropout,self.rng)
        if self.lag and frame>=self.lag:
            prev=self.raw[i-self.lag]
            if (int(prev["episode_index"]),int(prev["frame_index"]))!=(ep,frame-self.lag):
                raise ValueError("history crosses a boundary")
            x=inject(x,self.prepare(prev)["image"]["base_0_rgb"])
        return self.finish(x)

def build(config, **opts):
    data=config.data.create(config.assets_dirs,config.model)
    raw=dl.create_torch_dataset(data,config.model.action_horizon,config.model)
    return Extended(raw,data,**opts)
