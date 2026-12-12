"""Portable synthetic acceptance checks. Run: python smoke_test.py"""
import copy
import numpy as np
import model
from examples import sample_context,sample_events,grouped_request,interface_example,embedding_example,last_five_example


def rejects(action):
    try:action()
    except ValueError:return
    raise AssertionError('Invalid input was unexpectedly accepted')


def main():
    assert len(model.ALL_MODELS)==13 and len(model.MODELS)==8
    interface_example(verbose=False)
    embedding_example(verbose=False)
    bounded20=dict(axes=[f'f{i}' for i in range(20)],
                   axis_types=['rate']*13+['binary_message']*7,prior_mean=[.2]*20)
    x20=np.r_[np.linspace(.1,.8,13),[0.,1.,0.,1.,0.,1.,0.]]
    for key in model.ALL_MODELS:
        actor=model.Learner(key,bounded20)
        actor.observe('in','A',x20,np.ones(20,bool),0)
        assert actor.mean('B',0).shape==(20,)
    expected={'model9':(.15,.15),'model10':(.155,.155),'model11':(.175,.175),
              'model12':(.175,.15),'model13':(.175,.1625)}
    actual=last_five_example()
    for key,value in expected.items():np.testing.assert_allclose(actual[key],value,atol=1e-12,rtol=0)
    c=sample_context();x=np.array([.9,1.,.4]);mask=np.ones(3,bool)
    for key in ['model9','model10','model11','model12','model13']:
        p={'s':.4}
        if key=='model10':p['reversion']=.2
        if key in model.TRANSFER:p['alpha']=.2
        a,b=model.Learner(key,c,p),model.Learner(key,c,p)
        a.observe('in','A',x,mask,0)
        b.observe('in','A',[.1,0.,.1],mask,0)
        if key in ['model9','model10','model12']:
            np.testing.assert_allclose(a.mean('B',0),b.mean('B',0),atol=1e-12,rtol=0)
        else:assert not np.allclose(a.mean('B',0),b.mean('B',0))
    for key in model.TRANSFER:
        actor=model.Learner(key,c,{'alpha':0.,'s':.4})
        before=actor.mean('B',0).copy();actor.observe('in','A',x,mask,0)
        np.testing.assert_allclose(actor.mean('B',0),before,atol=1e-12,rtol=0)
    actor=model.Learner('model11',c,{'alpha':.5})
    before=actor.mean('B',0).copy();actor.observe('in','A',[np.nan]*3,[False]*3,0)
    np.testing.assert_array_equal(before,actor.mean('B',0))
    rejects(lambda:actor.observe('in','A',x,mask,0))
    rejects(lambda:model.Learner('model11',c,{'phi':20.}))
    rejects(lambda:model.observation([.1,.2,.3],[True]*3,model.context(c)))
    request=grouped_request(sample_events(),c)
    rejects(lambda:model.model11(task='fit',request=request))
    future=copy.deepcopy(request);future['incoming_by_source']['A']['amindices'][0]=9
    rejects(lambda:model.model11(task='predict',request=future))
    conflict=copy.deepcopy(request);conflict['own_pooled']['member_values'][0,0]=.99
    rejects(lambda:model.model11(task='predict',request=conflict))
    print('PASS: 13-model public/stream equivalence; 20-style-compatible bounded and 768D interfaces;')
    print('last-five numeric example; source-routing controls; alpha=0; missingness; chronology;')
    print('binary/parameter errors; duplicate/future rejection. No data, fitting or network.')


if __name__=='__main__':main()
