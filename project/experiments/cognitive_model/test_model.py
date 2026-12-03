"""Scientific contracts: exact updates, ordering, hidden messages and fold isolation."""

import unittest
from dataclasses import replace

import numpy as np

from .beliefs import moments
from .config import ExperimentConfig
from .data import ObservationDataset,prepare_fold
from .regression import fit_coefficients,predict
from .replay import replay,Trials


def example():
    events=[("A","P"), ("P","A"), ("B","P"), ("P","B"), ("A","P"),
            ("Z","B"), ("P","A"), ("P","B"), ("B","P"), ("P","B")]
    records=[{"record_id":f"g1-m{i}","game_id":1,"amindex":i,"sender":a,"recipient":b,"year":1901,"season":"Spring"} for i,(a,b) in enumerate(events)]
    values=np.array([[1,0],[0,0],[0,1],[0,0],[2,0],[9,9],[.1,.1],[.2,.2],[.2,.3],[.3,.3]],float)
    return records,values


class CognitiveContracts(unittest.TestCase):
    def setUp(self): self.c=ExperimentConfig(n_components=2,calibration_messages=2,self_history_window=2,tau2_grid=(0.,1.),output_noise_sd_grid=(1.,))

    def test_exact_hierarchical_numbers_and_known_partner_protection(self):
        b=np.zeros(1)
        mg,ma,_=moments(np.array([1.,0.]),np.array([[1.],[0.]]),b,0,"hierarchical",1.,1.)
        _,mb,_=moments(np.array([1.,0.]),np.array([[1.],[0.]]),b,1,"hierarchical",1.,1.)
        np.testing.assert_allclose([mg[0],ma[0],mb[0]],[1/3,2/3,1/3])
        _,mb,_=moments(np.array([1.,4.]),np.array([[1.],[0.]]),b,1,"hierarchical",1.,1.)
        self.assertAlmostEqual(mb[0],1/23)

    def test_target_not_read_before_prediction_and_own_history_updates_after(self):
        records,values=example()
        a=replay(records,values,self.c)
        changed=values.copy();changed[6]=[50,-20]
        b=replay(records,changed,self.c)
        ia=a.row_indices.tolist().index(6);ib=a.row_indices.tolist().index(7)
        np.testing.assert_array_equal(a.X[ia],b.X[ia])
        self.assertFalse(np.allclose(a.Y[ia],b.Y[ia]))
        self.assertFalse(np.allclose(a.X[ib,:,0],b.X[ib,:,0]))

    def test_hidden_third_party_message_does_not_change_owner_features(self):
        records,values=example();a=replay(records,values,self.c)
        altered=values.copy();altered[5]=[-100,300]
        b=replay(records,altered,self.c)
        ix=[i for i,m in enumerate(a.metadata) if m["sender"]=="P"]
        np.testing.assert_array_equal(a.X[ix],b.X[ix])

    def test_echo_is_a_visible_unanswered_latest_input_proxy(self):
        records,values=example();result=replay(records,values,self.c)
        flags={m["amindex"]:m["immediate_response_proxy"] for m in result.metadata if m["sender"]=="P"}
        self.assertEqual(flags,{6:True,7:False,9:True})
        ix=result.row_indices.tolist().index(6)
        np.testing.assert_allclose(result.X[ix,:,result.names.index("phi")],[0,0])
        np.testing.assert_allclose(result.X[ix,:,result.names.index("kappa")],[2,0])

    def test_full_pooling_equals_zero_between_partner_variance(self):
        records,values=example()
        a=replay(records,values,self.c,"fully_pooled",0.)
        b=replay(records,values,self.c,"hierarchical",0.)
        np.testing.assert_allclose(a.X,b.X,atol=1e-12)

    def test_heldout_text_and_phase_cannot_change_fitted_transforms(self):
        rng=np.random.default_rng(1)
        records=[{"record_id":str(i),"game_id":1 if i<30 else 2,"amindex":i%30,
                  "sender":"A","recipient":"B","year":1901+i%3,"season":"Spring" if i%2 else "Fall"} for i in range(60)]
        vectors=rng.normal(size=(60,6));valid=np.ones(60,bool)
        data=ObservationDataset(records,vectors,valid,{})
        a=prepare_fold(data,(1,),(2,),self.c)
        changed=[dict(r) for r in records]
        for r in changed[30:]:r["year"]=2500
        v=vectors.copy();v[30:]=v[30:]*100+70
        b=prepare_fold(ObservationDataset(changed,v,valid,{}),(1,),(2,),self.c)
        np.testing.assert_allclose(a.projection.components_,b.projection.components_)
        np.testing.assert_allclose(a.context_coefficients,b.context_coefficients)
        np.testing.assert_allclose(a.residuals[:30],b.residuals[:30])
        with self.assertRaises(ValueError):prepare_fold(data,(1,2),(2,),self.c)

    def test_coefficient_posterior_and_predictive_density_match_direct_gaussian(self):
        rng=np.random.default_rng(2)
        x=rng.normal(size=(20,2,2));truth=np.array([.2,-.1])
        y=x@truth+rng.normal(0,.5,size=(20,2))
        trials=Trials(np.arange(20),x,y,np.zeros_like(y),("phi","kappa"),[],{})
        p=fit_coefficients(trials,.5,self.c)
        xf=x.reshape(40,2);yf=y.ravel();v0=np.eye(2)*.5**2
        covariance=np.eye(40)*.5**2+xf@v0@xf.T
        chol=np.linalg.cholesky(covariance)
        direct=-.5*(40*np.log(2*np.pi)+2*np.log(np.diag(chol)).sum()+yf@np.linalg.solve(covariance,yf))
        self.assertAlmostEqual(p.log_evidence,direct,places=9)
        result=predict(trials,p)
        self.assertTrue(np.isfinite(result["log_score"]).all())
        self.assertTrue((result["predictive_sd"]>0).all())

    def test_simulation_and_refitting_use_identical_generated_history(self):
        records,values=example()
        truth={"phi":.3,"kappa":.1,"rho":.2}
        generated=replay(records,values,self.c,simulate_coefficients=truth,simulation_noise_sd=.2,seed=4)
        refitted=replay(records,generated.generated_residuals,self.c)
        np.testing.assert_allclose(generated.X,refitted.X)
        np.testing.assert_allclose(generated.Y,refitted.Y)


if __name__=="__main__": unittest.main()
