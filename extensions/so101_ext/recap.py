"""Episode-local rewards, out-of-episode ridge critic and advantage labels."""
import numpy as np

def returns(rewards, gamma):
    out = np.empty(len(rewards))
    acc = 0.
    for i in reversed(range(len(out))):
        acc = rewards[i] + gamma * acc
        out[i] = acc
    return out

def advantage(rewards, values, n=50, gamma=.99):
    if n < 1 or not 0 < gamma <= 1 or len(values) != len(rewards):
        raise ValueError("invalid horizon, discount or length")
    # G_t - V_t minus its discounted residual at t+n. Terminal V=0.
    residual = np.r_[returns(rewards, gamma) - np.asarray(values), 0.]
    end = np.minimum(np.arange(len(values)) + n, len(values))
    return residual[:-1] - gamma**n * residual[end]

def labels(episodes, n=50, gamma=.99, fraction=.3, warmup=False):
    """Each episode is one COMPLETE contiguous trajectory, in dataset order."""
    if not episodes or not 0 < fraction < 1 or not 0 < gamma <= 1 or n < 1:
        raise ValueError("bad input")
    features, targets, human = [], [], []
    for e in episodes:
        h = np.asarray(e["intervention"])
        if h.ndim != 1 or not len(h) or not np.isin(h,[0,1]).all():
            raise ValueError("one binary intervention flag per frame")
        human.append(h.astype(bool))
        if warmup:
            continue
        x = np.asarray(e["features"],float)
        if x.ndim != 2 or len(x)!=len(h) or not np.isfinite(x).all() or not x.shape[1]:
            raise ValueError("invalid causal features")
        if e["success"] not in (0,1):
            raise ValueError("missing outcome")
        features.append(x)
        targets.append(np.r_[np.zeros(len(h)-1), float(e["success"])])
    if warmup:
        return [np.where(h,"positive","none").tolist() for h in human]
    if len(episodes)<3 or len(set(e["success"] for e in episodes))<2:
        raise ValueError("need multiple episodes with successes and failures")
    scores=[]
    for i,x in enumerate(features):
        # Leave out the whole scored trajectory, including its terminal outcome.
        train=np.concatenate(features[:i]+features[i+1:])
        y=np.concatenate([returns(r,gamma) for j,r in enumerate(targets) if j!=i])
        mean,scale=train.mean(0),train.std(0)
        scale[scale<1e-6]=1.
        z=(train-mean)/scale
        w=np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@(y-y.mean()))
        v=np.clip((x-mean)/scale@w+y.mean(),0,1)
        scores.append(advantage(targets[i],v,n,gamma))
    auto=np.concatenate([s[~h] for s,h in zip(scores,human)])
    if not len(auto) or not np.isfinite(auto).all() or np.ptp(auto)<1e-10:
        raise ValueError("no usable autonomous variation")
    threshold=np.quantile(auto,1-fraction)
    return [np.where(h | (s>=threshold),"positive","negative").tolist()
            for s,h in zip(scores,human)]

def condition(prompt, label, dropout=0., rng=None):
    if label not in ("none","positive","negative") or not 0<=dropout<=1:
        raise ValueError("invalid condition")
    if label=="none" or (dropout and rng.random()<dropout):
        return prompt
    return f"{prompt} Advantage: {label}."

if __name__=="__main__":
    import argparse,json
    parser=argparse.ArgumentParser()
    parser.add_argument("episodes")
    parser.add_argument("--warmup",action="store_true")
    parser.add_argument("--n",type=int,default=50)
    args=parser.parse_args()
    with open(args.episodes) as f:
        print(json.dumps(labels(json.load(f),n=args.n,warmup=args.warmup)))
