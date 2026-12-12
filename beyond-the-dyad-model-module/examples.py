"""Synthetic examples for the unmodified model.py. No fitting or real data."""
import copy
import numpy as np
import model


def sample_context():
    return dict(axes=['rate','event','other_rate'],axis_types=['rate','binary_message','rate'],
                prior_mean=[.2,.03,.1],phi=20.,boundary_weight=.2,n_draws=8)


def sample_events():
    # Only P's visible events. Gaps in global amindex are intentional.
    return [dict(index=0,kind='out',partner='A',x=[.1,0.,.2],mask=[True]*3),
            dict(index=2,kind='in',partner='A',x=[.8,1.,np.nan],mask=[True,True,False]),
            dict(index=5,kind='out',partner='B',x=[.3,0.,.1],mask=[True]*3),
            dict(index=7,kind='in',partner='B',x=[.5,0.,.2],mask=[True]*3)]


def grouped_request(events,context):
    d=len(context['axes'])
    def group(selected):
        return dict(message_ids=[f'g1-m{e["index"]}' for pos,e in selected],
                    amindices=np.array([e['index'] for pos,e in selected],dtype=int),
                    visible_positions=np.array([pos for pos,e in selected],dtype=int),
                    member_values=np.array([e['x'] for pos,e in selected],dtype=float).reshape(-1,d),
                    member_valid=np.array([e['mask'] for pos,e in selected],dtype=bool).reshape(-1,d))
    def chosen(kind,partner=None):
        return [(pos,e) for pos,e in enumerate(events) if e['kind']==kind and (partner is None or e['partner']==partner)]
    return dict(message_id='g1-m9',game_id=1,owner='P',recipient='C',amindex=9,phase=1,
                conditioning='history_only',visible_events=len(events),_model_context=context,
                incoming_by_source={p:group(chosen('in',p)) for p in ['A','B','C']},
                outgoing_by_recipient={p:group(chosen('out',p)) for p in ['A','B','C']},
                own_pooled=group(chosen('out')))


def last_five_example():
    # Pseudocount mean .2 and twenty .075 sends give b=.10; s=.5 -> c=.15.
    c=dict(axes=['one_style'],axis_types=['rate'],prior_mean=[.2])
    print('Synthetic last-five example: b=.10, mu=.20, s=.5, incoming A=.40')
    result={}
    for key in ['model9','model10','model11','model12','model13']:
        p={'s':.5}
        if key=='model10':p['reversion']=.1
        if key in model.TRANSFER:p['alpha']=.1
        actor=model.Learner(key,c,p)
        for index in range(20):actor.observe('out','A',[.075],[True],index)
        actor.observe('in','A',[.4],[True],20)
        a,b=float(actor.mean('A',0)[0]),float(actor.mean('B',0)[0])
        result[key]=(a,b)
        print(f'{key:7s} -> A: {a:.5f}; B: {b:.5f}')
    return result


def interface_example(verbose=True):
    context=sample_context();events=sample_events();request=grouped_request(events,context)
    for key,call in model.ALL_MODELS.items():
        public=call(task='predict',request=copy.deepcopy(request),seed=42)
        actor=model.Learner(key,context)
        for e in events:actor.observe(e['kind'],e['partner'],e['x'],e['mask'],e['index'])
        np.testing.assert_allclose(public['mean'],actor.mean('C',1),atol=1e-12,rtol=0)
        assert public['max_seen_amindex']==7<request['amindex']
        draws=call(task='simulate',request=copy.deepcopy(request),seed=42)['draws']
        assert draws.shape==(8,3) and np.isfinite(draws).all()
        assert set(np.unique(draws[:,1]))<={0.,1.}
        if verbose:print(key,'mean=',np.round(public['mean'],5),'draws=',draws.shape,'last_seen=',public['max_seen_amindex'])


def embedding_example(verbose=True):
    d=768
    c=dict(axes=[f'z{i:03d}' for i in range(d)],axis_types=['embedding']*d,prior_mean=np.zeros(d),
           data_scale=np.full(d,.1),drift_basis=np.eye(4,d),noise_scale=1.,n_draws=4)
    x=np.zeros(d);x[:3]=[-.8,.25,-.1];x/=np.linalg.norm(x)
    for key in model.ALL_MODELS:
        actor=model.Learner(key,c)
        actor.observe('in','A',x,np.ones(d,bool),0)
        mean=actor.mean('B',0);draws=model.draw_observations(mean,actor.c,42,4)
        assert mean.shape==(768,) and draws.shape==(4,768)
        assert np.isfinite(draws).all()
    if verbose:print('All 13 models accepted 768D embeddings, negative values, and a 4D drift basis.')


if __name__=='__main__':
    last_five_example()
    interface_example()
    embedding_example()
    print('Examples passed. Synthetic only; no optimization, files or network.')
