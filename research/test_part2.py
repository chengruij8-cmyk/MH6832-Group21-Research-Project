"""Synthetic unit tests only; no trained-policy evidence."""
import unittest
from risk_metrics import cvar, summarize
from analyze_results import analyze, MODELS, SCENARIOS
from market_path_reference import paths

def fixture():
    return [dict(model=m,train_seed=str(k),scenario=s,episode_id=str(i),discounted_reward=x-(s!="normal")) for m in MODELS for k in (1,2,3) for s in SCENARIOS for i,x in enumerate([-4,-1,1,2,7])]

class Tests(unittest.TestCase):
    def test_tail(self):
        self.assertAlmostEqual(cvar([-4,-1,1,2,7],.3),-3)
        self.assertEqual(cvar([2],.05),2)
        self.assertEqual(cvar([-4,-1,1,2,7],1),1)
    def test_invalid(self):
        for x in ([],[float("nan")],[float("inf")]):
            with self.assertRaises(ValueError): cvar(x,.2)
    def test_paths(self):
        a=list(paths(5))
        self.assertEqual(a,list(paths(5)))
        self.assertTrue(all(len(p)==11 for _,s in a for p in s.values()))
    def test_full(self):
        out=analyze(fixture())
        self.assertEqual(len(out),27)
        for r in out:
            self.assertAlmostEqual(r["delta_mean"],0 if r["scenario"]=="normal" else -1)
    def test_duplicate(self):
        a=fixture()
        with self.assertRaises(ValueError): analyze(a+[a[0]])
    def test_missing(self):
        with self.assertRaises(ValueError): analyze(fixture()[1:])
if __name__=="__main__": unittest.main()
