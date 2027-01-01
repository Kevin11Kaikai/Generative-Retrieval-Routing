"""Unit contracts for strict chronology, gating, benchmarks and statistical units."""
import unittest
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from src.evaluation.beauty_hybrid import fuse, rank, metrics
from src.transfer import graph, routing, statistics, windows
from src.transfer.io import OUT, DATA, NAMES, ROOT, load, read, sha, digest


class ChronologyTests(unittest.TestCase):
    def test_time_ties_and_oov_do_not_move_the_goalposts(self):
        source=[(1,0),(1,1),(3,2),(4,-1),(4,0),(6,3),(7,5)]
        out=windows.choose(source,{"a":(1,4),"b":(4,6),"c":(6,9)})
        self.assertEqual(out["a"],([0,1],2,3,[1,1],2))
        self.assertEqual(out["b"],([0,1,2],-1,4,[1,1,3],3))
        self.assertEqual(out["c"],([0,1,2,0],3,6,[1,1,3,4],4))

    def test_observation_and_history_boundaries(self):
        rows=[(t,t) for t in range(32)]
        q=windows.choose(rows,{"w":(30,31)})["w"]
        self.assertEqual(q[0],list(range(10,30)))
        self.assertEqual(q[-1],30)
        self.assertEqual(windows.choose([(2,1),(2,4),(3,-1)],{"w":(1,3)}),{})

    def test_label_not_visible_to_gate(self):
        rng=np.random.default_rng(13)
        matrix=csr_matrix(rng.random((60,60)))
        g=(matrix,np.arange(60)+1,np.arange(20),.65)
        x=np.array([[1,2,3,0],[5,1,0,0]])
        r=dict(x=x,history_days=np.array([[2,4,7,0],[3,8,0,0]]),total=np.array([3,2]),
               days=np.array([10,10]),y=np.array([6,5]),user=np.array([1,2]))
        a=graph.graph_features(g,graph.plain_request(r))
        r.update(y=np.array([-1,17]),user=np.array([123,345]),tiger=np.array([4,8]))
        b=graph.graph_features(g,graph.plain_request(r))
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])
        self.assertSetEqual(set(routing.features(a)),{"features","names","margin","last"})
        r["days"][0]=7
        with self.assertRaises(ValueError):
            graph.graph_features(g,graph.plain_request(r))

    def test_sparse_scoring_with_repeats_and_ties(self):
        rng=np.random.default_rng(586)
        a=rng.integers(0,3,(31,54)).astype(float)
        a[5]=0
        x=np.array([[1,2,0,0,0,0],[6,0,0,0,0,0],[4,4,6,7,29,5]])
        for d in (.5,1):
            idx,sc=graph.top_rows(csr_matrix(a),x,d,batch=2)
            for i,row in enumerate(x):
                positions=(row[row>0]-1)[-5:][::-1]
                scores=(a[positions]*(d**np.arange(len(positions)))[:,None]).sum(axis=0)
                expected=np.argsort(-scores,kind="stable")[:20]
                np.testing.assert_array_equal(idx[i],expected)
                np.testing.assert_allclose(sc[i],scores[expected])

    def test_reference_and_causal_coverage(self):
        if not (DATA/"sports/learn.npz").exists():
            self.skipTest("Requires local Amazon cohorts")
        for d in NAMES:
            a=load(OUT/d/"catalog.json")
            self.assertEqual(a["interactions"]-3*a["users"],a["train"])
            self.assertEqual(a["metadata_missing"],0)
            for part,(lo,hi) in windows.WINDOWS.items():
                r=graph.requests(d,part)
                self.assertEqual(len(np.unique(r["user"])),len(r["y"]))
                self.assertTrue((r["history_days"].max(axis=1)<r["days"]).all())
                self.assertTrue(((r["days"]*windows.DAY>=lo)&(r["days"]*windows.DAY<hi)).all())
                self.assertTrue(np.all(np.diff((r["x"]>0).astype(int),axis=1)<=0))
                self.assertTrue((r["x"].max()<=a["items"]) and (r["x"][:,0]>0).all())


class RoutingTests(unittest.TestCase):
    def test_all_ties_exact_budget_no_label(self):
        s=np.zeros(301)
        t=routing.ties("learn",len(s))
        for q in routing.BUDGETS:
            a,rule=routing.at_budget(s,t,q)
            self.assertEqual(a.sum(),int(q*len(s)))
            np.testing.assert_array_equal(a,routing.apply_rule(s,t,rule))
            self.assertTrue(0.<rule["probability"]<1.)

    def test_nearly_equal_scores(self):
        x=np.array([1.,np.nextafter(1.,0.),.4,.2])
        t=routing.ties("future",len(x))
        mask,rule=routing.at_budget(x,t,.25)
        np.testing.assert_array_equal(mask,[True,False,False,False])
        np.testing.assert_array_equal(mask,routing.apply_rule(x,t,rule))

    def test_random_expectation_and_sign(self):
        g=np.array([1,0,2,3,0])
        f=np.array([0,4,1,4,0])
        estimates=[]
        self.assertGreater(routing.DCG[f[2]]-routing.DCG[g[2]],0.)
        self.assertLess(routing.DCG[f[3]]-routing.DCG[g[3]],0.)
        for group in combinations(range(5),2):
            mask=np.isin(np.arange(5),group)
            estimates.append(routing.summarize_policy(g,f,mask)["NDCG@10"])
        self.assertAlmostEqual(np.mean(estimates),routing.random_metrics(g,f,.4)["NDCG@10"])

    def test_conditional_expert_training_uses_signed_utility(self):
        from threadpoolctl import threadpool_limits
        rng=np.random.default_rng(98)
        x=rng.normal(size=(1800,4))
        c=dict(names=np.asarray(["context","margin","total","age"]),features=x,
               margin=x[:,1],last=(x[:,0]>0).astype(int))
        g=np.where(x[:,0]>0,0,1)
        f=np.where(x[:,0]>0,1,0)
        with threadpool_limits(limits=1):
            model=routing.fit(c,g,f,2)
            self.assertTrue(model["shrink_item"][1]>0>model["shrink_item"][0])
            policy=routing.tune_gate(model,c,g,f)
            masks,info,_=routing.evaluate_gate("future",model,policy,c,g,f,other=model)
        self.assertGreater(info["policies"]["learned"]["50"]["over_random"]["NDCG@10"],.39)
        self.assertEqual(int(masks["learned_50"].sum()),900)

    def test_user_seed_clustering(self):
        rng=np.random.default_rng(37)
        x=rng.uniform(size=(3,800))
        ids=[np.arange(800),np.arange(800)]
        info=statistics.clustered_macro([x,-x],ids,rng,101)
        self.assertEqual(info["overlap"],800)
        self.assertEqual(info["unique_reviewers"],800)
        np.testing.assert_allclose(info["ci95"],[0,0],atol=1e-11)
        self.assertAlmostEqual(info["delta"],0.)

    def test_full_catalog_no_sampled_negatives(self):
        ids=np.arange(20)[None,:]
        other=ids[:,::-1]
        combined=fuse(ids,other,.5,10)
        self.assertEqual(len(np.unique(combined)),10)
        self.assertEqual(rank(combined,np.array([-1]))[0],0)
        self.assertAlmostEqual(metrics(np.array([0,2,10],np.uint8))["NDCG@10"],
                               (1/np.log2(3)+1/np.log2(11))/3)


class NeuralTests(unittest.TestCase):
    def test_sasrec_prefix_matches_upstream_predict(self):
        if not (ROOT/"upstream/SASRec.pytorch/python/model.py").exists():
            self.skipTest("Clone the pinned upstream SASRec implementation first")
        import torch
        from src.transfer.training import sas_model, sas_logits, row_arrays, checkpoint_subset
        from src.transfer.gru import GRU4Rec
        torch.manual_seed(13)
        torch.set_num_threads(2)
        model=sas_model(50,1,.2,"cpu").eval()
        dataset={"sequences":[[0,2,7,0,11,5]]}
        x,y=row_arrays(dataset,np.array([[0,2],[0,4]]))
        np.testing.assert_array_equal(y,[7,11])
        np.testing.assert_array_equal(x[:,:4],[[1,3,0,0],[1,3,8,1]])
        with torch.inference_mode():
            actual=sas_logits(model,x)
            for i,ln in enumerate([2,4]):
                expected=model.predict(None,x[i:i+1,:ln],np.arange(1,51)[None,:])
                torch.testing.assert_close(actual[i:i+1],expected,atol=1e-6,rtol=1e-5)
            z=GRU4Rec(50,.2).eval()
            v=z(torch.as_tensor(x))
            torch.testing.assert_close(v[:1],z(torch.as_tensor(x[:1,:2])))
        n=7801
        self.assertEqual(len(set(checkpoint_subset(n))&set(graph.subset(n))),0)
        self.assertEqual(len(checkpoint_subset(n))+len(graph.subset(n)),n)


if __name__=="__main__":
    unittest.main()
