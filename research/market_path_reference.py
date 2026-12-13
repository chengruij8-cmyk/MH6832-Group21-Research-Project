"""Independent reference path generator; not integrated with upstream RL wrappers."""
import math
import random

def paths(n, seed=42, steps=10, p=.05):
    rng=random.Random(seed)
    a=math.exp(-.2)
    eta=math.sqrt((1-math.exp(-.4))/4)
    for episode in range(n):
        series={s:[1.0] for s in ("normal","high_volatility","jump")}
        for _ in range(steps):
            z=rng.gauss(0,1)
            b=rng.random()<p
            for s,x in series.items():
                x.append(1+a*(x[-1]-1)+eta*z*(2 if s=="high_volatility" else 1)-(3*eta*b if s=="jump" else 0))
        yield episode,series

if __name__=="__main__":
    x=list(paths(2))
    assert x==list(paths(2))
    assert all(len(v)==11 for _,s in x for v in s.values())
    print("Reference path checks passed; no trained policies evaluated.")
