"""Small cognitive models. Pure forward code; no fitting or file I/O.

model1..model8 consume grouped InputBuilder requests. Learner exposes exactly
those updates incrementally to fit_model.py. Parameters are fixed during a
trajectory; behavioral draws are not parameter-posterior samples.
Sources and approximations: docs/cognitive-evaluation.md, section 11.
"""
from __future__ import annotations
from collections.abc import Mapping
import numpy as np

EPS = 1e-6
VERSION = 'cognitive-models-v4-separated-adaptation'
NAMES = dict(model1='own_history', model2='autonomous_phase', model3='shared_delta',
    model4='partner_delta', model5='hierarchical_adf', model6='two_stage_habit',
    model7='episodic_retrieval', model8='relative_audience',model9='population_shrinkage_control',
    model10='autonomous_mean_reversion',model11='direct_global_absorption',
    model12='direct_partner_absorption',model13='direct_partial_transfer')

# Cross-partner update fractions are fixed hypotheses, not additional fit parameters.
TRANSFER = {'model11':1.,'model12':0.,'model13':.5}


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -40., 40.)))


def logit(x):
    x = np.clip(np.asarray(x, float), EPS, 1-EPS)
    return np.log(x)-np.log1p(-x)


def integer(value, name, minimum=0):
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in 'iuf' or not np.isfinite(a):
        raise ValueError(f'{name} must be a finite integer')
    number = int(a)
    if number != a or number < minimum:
        raise ValueError(f'Invalid {name}: {value}')
    return number


def bounded(value, low, high, name):
    a = np.asarray(value, float)
    if a.ndim or not np.isfinite(a) or not low <= a <= high:
        raise ValueError(f'{name} must be a scalar in [{low},{high}]')
    return float(a)


def context(raw):
    axes, types = list(raw['axes']), list(raw['axis_types'])
    d = len(axes)
    if not d or len(set(axes)) != d or len(types) != d:
        raise ValueError('Invalid axis schema')
    embedding=all(t=='embedding' for t in types)
    if not embedding and any(t not in ('rate', 'binary_message') for t in types):
        raise ValueError('Mixed bounded/embedding observation spaces are unsupported')
    prior = np.asarray(raw['prior_mean'], float)
    if prior.shape != (d,) or not np.isfinite(prior).all() or (not embedding and ((prior < 0)|(prior > 1)).any()):
        raise ValueError('Invalid training prior')
    scale=np.asarray(raw.get('data_scale',np.ones(d)),float)
    basis_value=raw.get('drift_basis')
    basis=np.asarray(basis_value if basis_value is not None else
                     (np.eye(d) if embedding else np.empty((0,d))),float)
    if not basis.size: basis=np.empty((0,d))  # JSON roundtrip of a bounded context's empty basis
    if scale.shape!=(d,) or not np.isfinite(scale).all() or (scale<=0).any(): raise ValueError('Invalid training scales')
    if basis.ndim!=2 or basis.shape[1]!=d or not np.isfinite(basis).all(): raise ValueError('Invalid drift basis')
    return dict(axes=axes, axis_types=types, d=d, embedding=embedding,
        prior_mean=prior.copy() if embedding else np.clip(prior.copy(), EPS, 1-EPS),
        data_scale=scale.copy(),drift_basis=basis.copy(),
        noise_scale=bounded(raw.get('noise_scale',1.),.05,5.,'noise_scale'),
        binary=np.array(types)=='binary_message',
        kappa0=bounded(raw.get('kappa0', 5.), EPS, 1e6, 'kappa0'),
        phi=bounded(raw.get('phi', 20.), 2., 200., 'phi'),
        boundary_weight=bounded(raw.get('boundary_weight', .2), .01, .99, 'boundary_weight'),
        prior_variance=bounded(raw.get('prior_variance', 1.), EPS, 100., 'prior_variance'),
        n_draws=integer(raw.get('n_draws', 128), 'n_draws', 1))


def parameter_specs(model_id, d, c=None):
    """name, size, lower, upper, default, transform; one source for all fits."""
    if model_id not in NAMES:
        raise ValueError(f'Unknown model {model_id}')
    common = [('phi',1,2.,200.,20.,'log'), ('boundary_weight',1,.01,.99,.2,'linear')]
    rank=d
    if c is not None and c.get('embedding',False):
        common=[('noise_scale',1,.05,5.,1.,'log')]
        rank=len(c['drift_basis'])
    rate = [('alpha',1,0.,1.,.1,'linear'), ('w',1,0.,1.,.5,'linear')]
    return common + {
        'model1': [],
        'model2': [('nu',1,0.,.2,.01,'linear'), ('drift',rank,-3.,3.,0.,'linear'), ('stage',rank,-1.,1.,0.,'linear')],
        'model3': rate, 'model4': rate,
        'model5': [('rho',1,0.,1.,.5,'linear'), ('w',1,0.,1.,.5,'linear')],
        'model6': [('alpha',1,0.,1.,.2,'linear'), ('consolidation',1,0.,1.,.02,'linear'),
                   ('forget',1,0.,1.,.02,'linear'), ('w',1,0.,1.,.5,'linear')],
        'model7': [('decay',1,0.,2.,.5,'linear'), ('cue',1,0.,6.,0.,'linear'), ('w',1,0.,1.,.5,'linear')],
        'model8': [('contrast',1,-2.,2.,.5,'linear')],
        'model9': [('s',1,0.,1.,.5,'linear')],
        'model10': [('s',1,0.,1.,.5,'linear'),('reversion',1,0.,1.,.01,'linear')],
        **{k:[('s',1,0.,1.,.5,'linear'),('alpha',1,0.,1.,.01,'linear')] for k in TRANSFER},
    }[model_id]


def parameters(model_id, d, supplied=None, c=None):
    specs = parameter_specs(model_id,d,c)[1 if c is not None and c.get('embedding',False) else 2:]
    supplied = {} if supplied is None else supplied
    if not isinstance(supplied, Mapping) or set(supplied)-{s[0] for s in specs}:
        raise ValueError('Unknown mechanism parameter or non-mapping parameters')
    result = {}
    for name,size,low,high,default,_ in specs:
        a = np.asarray(supplied.get(name,default),float)
        if size==1 and name not in ('drift','stage'):
            result[name] = bounded(a,low,high,name)
        else:
            if a.ndim==0: a=np.full(size,float(a))
            if a.shape!=(size,) or not np.isfinite(a).all() or ((a<low)|(a>high)).any():
                raise ValueError(f'{name} must be finite [{size}] in [{low},{high}]')
            result[name]=a.copy()
    return result


def observation(values, valid, c):
    x,m=np.asarray(values,float),np.asarray(valid,bool)
    if x.shape!=(c['d'],) or m.shape!=x.shape:
        raise ValueError('Observation/mask must match axis schema')
    if not np.isfinite(x[m]).all() or (not c['embedding'] and ((x[m]<0)|(x[m]>1)).any()):
        raise ValueError('Valid observations must be finite rates in [0,1]')
    binary=m & c['binary']
    if not np.isclose(x[binary],np.round(x[binary]),atol=1e-8,rtol=0).all():
        raise ValueError('Binary message observations must be 0/1')
    return np.where(m,x,0.),m.copy()


def draw_observations(mean,c,rng,size):
    size=integer(size,'sample count',1)
    p=np.asarray(mean,float)
    if p.shape!=(c['d'],) or not np.isfinite(p).all(): raise ValueError('Invalid mean')
    rng=np.random.default_rng(rng)
    if c['embedding']:
        return p+rng.normal(size=(size,c['d']))*c['data_scale']*c['noise_scale']
    p=np.clip(p,EPS,1-EPS)
    result=(rng.random((size,c['d']))<p).astype(float)
    rate=~c['binary']
    if rate.any():
        shape=(size,int(rate.sum()))
        continuous=rng.beta(c['phi']*p[rate],c['phi']*(1-p[rate]),size=shape)
        result[:,rate]=np.where(rng.random(shape)>=c['boundary_weight'],continuous,result[:,rate])
    return result


class Learner:
    """ONE player/game/parameter set. Observe only AFTER predicting.

    Only this player's sends/receipts advance its clock. A fresh instance is
    required for every fit evaluation or generated trajectory.
    """
    def __init__(self,model_id,model_context,mechanism=None):
        self.c=context(model_context)
        self.model_id=model_id
        self.p=parameters(model_id,self.c['d'],mechanism,self.c)
        c=self.c
        self.n=self.own_messages=0
        self.last_seen=-1
        self.own_sum=c['kappa0']*c['prior_mean']
        self.own_count=np.full(c['d'],c['kappa0'])
        self.base_sum,self.base_count=self.own_sum.copy(),self.own_count.copy()
        self.shared=c['prior_mean'].copy()
        self.fast,self.slow=self.shared.copy(),self.shared.copy()
        self.traces,self.memories={},[]
        self.total,self.count=np.zeros(c['d']),np.zeros(c['d'])
        self.partner_sum,self.partner_count={},{}
        self.partner_index={}
        self.general_weight=np.ones(c['d'])
        self.general_input=np.zeros(c['d'])
        self.routed_states={}
        self.belief_mean=(c['prior_mean'] if c['embedding'] else logit(c['prior_mean']))[:,None].copy()
        self.belief_cov=np.full((c['d'],1,1),self.p.get('rho',.5)*c['prior_variance'])
        if c['embedding']: self.belief_cov*=c['data_scale'][:,None,None]**2

    @property
    def baseline(self):
        return finish_mean(self.base_sum/self.base_count,self.c)

    def _ensure_partner(self,partner):
        if partner not in self.partner_index:
            a=self.belief_mean.shape[1]
            self.partner_index[partner]=a
            self.belief_mean=np.pad(self.belief_mean,((0,0),(0,1)))
            self.belief_cov=np.pad(self.belief_cov,((0,0),(0,1),(0,1)))
            self.belief_cov[:,a,a]=(1-self.p['rho'])*self.c['prior_variance']
            if self.c['embedding']: self.belief_cov[:,a,a]*=self.c['data_scale']**2
        return self.partner_index[partner]

    def _route_state(self,partner):
        # An unseen partner inherits ALL earlier cross-partner updates.
        if partner not in self.routed_states:
            self.routed_states[partner]=(self.general_weight.copy(),self.general_input.copy())
        return self.routed_states[partner]

    def observe(self,kind,partner,values,valid,amindex):
        if kind not in ('in','out'): raise ValueError('Event kind must be in/out')
        index=integer(amindex,'amindex')
        if index<=self.last_seen: raise ValueError('Repeated/nonchronological event')
        x,mask=observation(values,valid,self.c)
        p,c,key=self.p,self.c,self.model_id
        if key=='model6': self.fast+=p['forget']*(c['prior_mean']-self.fast)
        if kind=='out':
            if self.own_messages<20:
                self.base_sum+=x; self.base_count+=mask
            self.own_sum+=x; self.own_count+=mask; self.own_messages+=1
        elif key=='model3':
            self.shared+=p['alpha']*np.where(mask,x-self.shared,0.)
        elif key=='model4':
            trace=self.traces.setdefault(partner,c['prior_mean'].copy())
            trace+=p['alpha']*np.where(mask,x-trace,0.)
        elif key=='model5':
            a=self._ensure_partner(partner)
            m,cov=self.belief_mean,self.belief_cov
            q=m[:,0]+m[:,a] if c['embedding'] else np.clip(sigmoid(m[:,0]+m[:,a]),EPS,1-EPS)
            h=np.ones(c['d']) if c['embedding'] else q*(1-q)
            u=cov[:,:,0]+cov[:,:,a]
            v=np.maximum(cov[:,0,0]+cov[:,a,a]+2*cov[:,0,a],0.)
            factor=np.where(c['binary'],1.,c['boundary_weight']+(1-c['boundary_weight'])/(c['phi']+1))
            noise=(c['noise_scale']*c['data_scale'])**2 if c['embedding'] else h*factor
            floor=c['data_scale']**2*1e-12 if c['embedding'] else 1e-8
            denominator=np.maximum(h*h*v+noise,floor)
            m+=u*(h*np.where(mask,x-q,0.)/denominator)[:,None]
            cov-=u[:,:,None]*u[:,None,:]*(h*h/denominator*mask)[:,None,None]
            self.belief_cov=.5*(cov+cov.transpose(0,2,1))
            if not np.isfinite(m).all() or not np.isfinite(self.belief_cov).all():
                raise FloatingPointError('Nonfinite ADF state')
            if np.min(np.diagonal(self.belief_cov,axis1=1,axis2=2)) < -1e-8:
                raise FloatingPointError('Negative ADF variance')
        elif key=='model6':
            self.fast+=p['alpha']*np.where(mask,x-self.fast,0.)
        elif key=='model7':
            self.memories.append((self.n,partner,x.copy(),mask))
        elif key=='model8':
            self.total+=x; self.count+=mask
            self.partner_sum.setdefault(partner,np.zeros(c['d']))[:] += x
            self.partner_count.setdefault(partner,np.zeros(c['d']))[:] += mask
        elif key=='model10':
            # Count receipts even when their style is hidden: content is never read.
            a=p['reversion']
            self.general_weight*=1-a
            self.general_input=(1-a)*self.general_input+a*c['prior_mean']
        elif key in TRANSFER:
            self._route_state(partner)
            cross=TRANSFER[key]
            for target,(weight,total) in self.routed_states.items():
                a=p['alpha']*(1. if target==partner else cross)*mask
                weight*=1-a; total[:]=(1-a)*total+a*x
            a=p['alpha']*cross*mask
            self.general_weight*=1-a
            self.general_input=(1-a)*self.general_input+a*x
        if key=='model6': self.slow+=p['consolidation']*(self.fast-self.slow)
        self.n+=1
        self.last_seen=index

    def mean(self,recipient,phase):
        c,p,base=self.c,self.p,self.baseline
        if self.model_id=='model1': mean=self.own_sum/self.own_count
        elif self.model_id=='model2':
            familiarity=-np.expm1(-p['nu']*self.n)
            phase=integer(phase,'public phase')
            if c['embedding']:
                mean=base+((p['drift']*familiarity+p['stage']*phase)@c['drift_basis'])*c['data_scale']
            else: mean=sigmoid(logit(base)+p['drift']*familiarity+p['stage']*phase)
        elif self.model_id=='model3': mean=(1-p['w'])*base+p['w']*self.shared
        elif self.model_id=='model4': mean=(1-p['w'])*base+p['w']*self.traces.get(recipient,c['prior_mean'])
        elif self.model_id=='model5':
            a=self._ensure_partner(recipient)
            learned=self.belief_mean[:,0]+self.belief_mean[:,a]
            mean=(1-p['w'])*base+p['w']*(learned if c['embedding'] else sigmoid(learned))
        elif self.model_id=='model6': mean=(1-p['w'])*base+p['w']*self.slow
        elif self.model_id=='model7':
            total,count=c['kappa0']*base,np.full(c['d'],c['kappa0'])
            for pos,source,x,mask in self.memories:
                weight=(1+self.n-1-pos)**(-p['decay'])*np.exp(p['cue']*(source==recipient))
                total+=weight*x; count+=weight*mask
            mean=(1-p['w'])*base+p['w']*total/count
        elif self.model_id=='model9':
            mean=(1-p['s'])*base+p['s']*c['prior_mean']
        elif self.model_id=='model10' or self.model_id in TRANSFER:
            initial=(1-p['s'])*base+p['s']*c['prior_mean']
            weight,total=((self.general_weight,self.general_input) if self.model_id=='model10'
                          else self._route_state(recipient))
            mean=weight*initial+total
        else:
            overall=(c['kappa0']*base+self.total)/(c['kappa0']+self.count)
            s=self.partner_sum.get(recipient,np.zeros(c['d']))
            n=self.partner_count.get(recipient,np.zeros(c['d']))
            other=(c['kappa0']*overall+s)/(c['kappa0']+n)
            mean=(base+p['contrast']*(other-overall) if c['embedding'] else
                  sigmoid(logit(base)+p['contrast']*(logit(other)-logit(overall))))
        if not np.isfinite(mean).all(): raise FloatingPointError('Nonfinite model mean')
        return finish_mean(mean,c)

    def snapshot(self):
        state=dict(visible_events=self.n,own_messages=self.own_messages,
                   baseline=self.baseline.copy(),max_seen_amindex=self.last_seen)
        if self.model_id=='model1': state.update(own_sum=self.own_sum.copy(),own_count=self.own_count.copy())
        elif self.model_id=='model3': state['shared_trace']=self.shared.copy()
        elif self.model_id=='model4': state['partner_traces']={k:v.copy() for k,v in self.traces.items()}
        elif self.model_id=='model5':
            state.update(belief_mean=self.belief_mean.copy(),belief_covariance=self.belief_cov.copy(),
                         partner_index=dict(self.partner_index),approximation=(
                             'linear Gaussian belief update' if self.c['embedding'] else 'linearized Gaussian ADF'))
        elif self.model_id=='model6': state.update(fast_trace=self.fast.copy(),second_trace=self.slow.copy())
        elif self.model_id=='model7': state['memory_count']=len(self.memories)
        elif self.model_id=='model8': state.update(incoming_sum=self.total.copy(),incoming_count=self.count.copy())
        elif self.model_id=='model10' or self.model_id in TRANSFER:
            state.update(initial_style=(1-self.p['s'])*self.baseline+self.p['s']*self.c['prior_mean'],
                generic_weight=self.general_weight.copy(),generic_input=self.general_input.copy(),
                partner_states={k:dict(weight=a.copy(),input=q.copy()) for k,(a,q) in self.routed_states.items()},
                cross_partner_fraction=TRANSFER.get(self.model_id))
        return state


def finish_mean(mean,c):
    return np.asarray(mean,float) if c['embedding'] else np.clip(mean,EPS,1-EPS)


def events_from_request(request,c):
    """Flatten the existing contract, deduplicating own_pooled/object views."""
    if request.get('conditioning','history_only')!='history_only': raise ValueError('history_only required')
    n=integer(request['visible_events'],'visible_events')
    cutoff=integer(request['amindex'],'target amindex')
    records={}
    groups=[(g,'in',p) for p,g in request['incoming_by_source'].items()]
    groups += [(g,'out',p) for p,g in request['outgoing_by_recipient'].items()]
    groups += [(request['own_pooled'],'out',None)]
    for group,kind,partner in groups:
        ids=list(group['message_ids'])
        x,m=np.asarray(group['member_values']),np.asarray(group['member_valid'])
        pos,indices=group['visible_positions'],group['amindices']
        if x.shape!=(len(ids),c['d']) or m.shape!=x.shape or len(pos)!=len(ids) or len(indices)!=len(ids):
            raise ValueError('Grouped history shape mismatch')
        for j,mid in enumerate(ids):
            mid=str(mid); position=integer(pos[j],'visible position'); index=integer(indices[j],'historical amindex')
            if position>=n or index>=cutoff or mid==str(request['message_id']): raise ValueError('Current/future event in history')
            value,valid=observation(x[j],m[j],c)
            if mid in records:
                old=records[mid]
                if (old[:3]!=(position,index,kind) or not np.array_equal(old[5],valid)
                    or not np.array_equal(old[4],value)
                    or (old[3] is not None and partner is not None and old[3]!=partner)):
                    raise ValueError('Conflicting duplicate history event')
                if old[3] is None and partner is not None: records[mid]=(position,index,kind,partner,value,valid)
            else: records[mid]=(position,index,kind,partner,value,valid)
    result=sorted(records.values(),key=lambda e:e[0])
    if [e[0] for e in result]!=list(range(n)): raise ValueError('Visible event coverage/position mismatch')
    return result


def _call(model_id,args,task,request,seed):
    if task not in ('predict','simulate'): raise ValueError('Use external runner for fit')
    c=context(request['_model_context']); specs=parameter_specs(model_id,c['d'],c)[1 if c['embedding'] else 2:]
    if len(args)==1 and isinstance(args[0],Mapping): supplied=args[0]
    elif not args: supplied={}
    elif len(args)==len(specs): supplied=dict(zip([s[0] for s in specs],args))
    else: raise ValueError('Wrong number of mechanism parameters')
    learner=Learner(model_id,c,supplied)
    for _,index,kind,partner,value,valid in events_from_request(request,c): learner.observe(kind,partner,value,valid,index)
    mean=learner.mean(request['recipient'],request['phase'])
    result=dict(message_id=request['message_id'],mean=mean,state=learner.snapshot(),max_seen_amindex=learner.last_seen,
        uncertainty='fixed-parameter observable prediction',
        distribution=dict(family='diagonal_gaussian_v1' if c['embedding'] else 'independent_boundary_beta_v1',
                          phi=c['phi'],boundary_weight=c['boundary_weight'],noise_scale=c['noise_scale']))
    if task=='simulate': result['draws']=draw_observations(mean,c,seed,c['n_draws'])
    return result


def model1(*parameters,task,request,seed=None): return _call('model1',parameters,task,request,seed)
def model2(*parameters,task,request,seed=None): return _call('model2',parameters,task,request,seed)
def model3(*parameters,task,request,seed=None): return _call('model3',parameters,task,request,seed)
def model4(*parameters,task,request,seed=None): return _call('model4',parameters,task,request,seed)
def model5(*parameters,task,request,seed=None): return _call('model5',parameters,task,request,seed)
def model6(*parameters,task,request,seed=None): return _call('model6',parameters,task,request,seed)
def model7(*parameters,task,request,seed=None): return _call('model7',parameters,task,request,seed)
def model8(*parameters,task,request,seed=None): return _call('model8',parameters,task,request,seed)
def model9(*parameters,task,request,seed=None): return _call('model9',parameters,task,request,seed)
def model10(*parameters,task,request,seed=None): return _call('model10',parameters,task,request,seed)
def model11(*parameters,task,request,seed=None): return _call('model11',parameters,task,request,seed)
def model12(*parameters,task,request,seed=None): return _call('model12',parameters,task,request,seed)
def model13(*parameters,task,request,seed=None): return _call('model13',parameters,task,request,seed)

MODELS={f'model{i}':globals()[f'model{i}'] for i in range(1,9)}
CONTROLS={'model9':model9}
SEPARATED_MODELS={f'model{i}':globals()[f'model{i}'] for i in range(9,14)}
ALL_MODELS={**MODELS,**SEPARATED_MODELS}
