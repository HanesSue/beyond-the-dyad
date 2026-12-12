"""Offline tests for the source-only generator, including fake encoder models."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

BASE=Path(__file__).resolve().parents[1]
if not (BASE/'generate_style_vectors.py').exists():
    BASE=BASE/'outputs/style-generator-share-20261212-v1/beyond-the-dyad-style-generator'
sys.path.insert(0,str(BASE))
import generate_style_vectors as generator
import style_rules as rules


def test_emoticon_letters_do_not_enter_word_denominator():
    r=rules.extract('I can help :D')
    assert r['counts'][0]==1 and r['opportunities'][0]==3
    assert r['counts'][-1]==1


def test_zero_opportunity_and_unresolved_quote_are_not_valid_zero():
    r=rules.extract('Hello.')
    j=[x['id'] for x in rules.definitions()].index('contraction_choice')
    assert r['opportunities'][j]==0 and np.isnan(r['values'][j])
    ambiguous=rules.extract('The label is "a clear plan".')
    assert ambiguous['flags']['unresolved_quotations']
    assert not ambiguous['count_valid'].any()


def test_pooling_excludes_padding_and_normalizes():
    torch=pytest.importorskip('torch')
    hidden=torch.tensor([[[1.,0.],[0.,1.],[999.,999.]]])
    result=generator.pool_hidden(hidden,torch.tensor([[1,1,0]]),torch)
    np.testing.assert_allclose(result.numpy(),[[2**-.5,2**-.5]],atol=1e-7)


def test_encoder_length_masks_dedup_and_fixed_revision(monkeypatch,tmp_path):
    torch=pytest.importorskip('torch')
    calls=[]
    class Batch(dict):
        def to(self,device):return Batch({k:v.to(device) for k,v in self.items()})
    class Tokenizer:
        @classmethod
        def from_pretrained(cls,*a,**kw):calls.append(kw);return cls()
        def __call__(self,texts,**kw):
            ids=[list(range(1,len(t.split())+3)) for t in texts]
            if 'return_tensors' not in kw:return {'input_ids':ids}
            ids=[v[:kw['max_length']] for v in ids];width=max(map(len,ids))
            return Batch(input_ids=torch.tensor([v+[0]*(width-len(v)) for v in ids]),
                         attention_mask=torch.tensor([[1]*len(v)+[0]*(width-len(v)) for v in ids]))
    class Model:
        @classmethod
        def from_pretrained(cls,*a,**kw):calls.append(kw);return cls()
        def to(self,*a):return self
        def eval(self):return self
        def __call__(self,input_ids,attention_mask):
            basis=torch.arange(1,769,dtype=torch.float32)
            return SimpleNamespace(last_hidden_state=input_ids.float()[:,:,None]*basis[None,None,:])
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoTokenizer=Tokenizer,AutoModel=Model))
    texts=['hi there','hi there','x '*513,'unresolved quote']
    v,m,l=generator.embeddings(texts,np.array([True,True,True,False]),'cisr',
          dict(repo_id='FAKE/no-download',revision='fixed-sha'),2,'cpu',False,tmp_path)
    assert v.shape==(4,768) and m.tolist()==[True,True,False,False]
    assert l.tolist()==[4,4,515,4]
    np.testing.assert_array_equal(v[0],v[1])
    np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=1e-6)
    assert all(c['revision']=='fixed-sha' and not c['trust_remote_code'] for c in calls)
