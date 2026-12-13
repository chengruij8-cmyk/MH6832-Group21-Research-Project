"""Common lower-tail reward metrics; independent of RL implementation."""
import math
import statistics

def cvar(values, alpha):
    x = sorted(float(v) for v in values)
    if not x or not 0 < alpha <= 1 or not all(map(math.isfinite, x)):
        raise ValueError("finite nonempty rewards and 0 < alpha <= 1 required")
    m = alpha * len(x)
    k = min(int(m), len(x))
    return (sum(x[:k]) + ((m-k)*x[k] if k < len(x) else 0.0))/m

def summarize(values):
    x = list(values)
    tail = cvar(x, .2)
    mean = statistics.mean(x)
    return dict(n=len(x), mean=mean, cvar20=tail, cvar05=cvar(x,.05),
                sd=statistics.stdev(x) if len(x)>1 else None,
                loss_probability=sum(v<0 for v in x)/len(x),
                mean_cvar=.5*(mean+tail))

if __name__ == "__main__":
    x = [-4,-1,1,2,7]
    assert cvar(x,.2)==-4
    assert cvar(x,1)==1
    assert abs(cvar(x,.3)-(-3))<1e-12
    assert summarize(x)["mean_cvar"]==-1.5
    print(summarize(x))
