"""No real fitting: source-neutralization, missingness and routing checks."""
import numpy as np
import pytest
import model
import source_ablation as ablation


@pytest.fixture(autouse=True)
def numerical_modules(monkeypatch):
    monkeypatch.setattr(ablation,'np',np,raising=False)
    monkeypatch.setattr(ablation,'model',model,raising=False)


def test_declared_zero_strong_mask_and_route_checks():
    ablation.mechanism_checks()


@pytest.mark.parametrize('key',['model9','model10','model11','model12','model13'])
def test_only_incoming_source_a_is_neutralized(key):
    c=model.context(dict(axes=['rate'],axis_types=['rate'],prior_mean=[.2]))
    p={'s':.4}
    if key=='model10':p['reversion']=.3
    if key in model.TRANSFER:p['alpha']=.3
    pair=ablation.Pair(key,c,p,'A')
    # Ordinary source B and own output are identical in all three branches.
    pair.reveal('in','B',np.array([.8]),np.array([True]),1)
    pair.reveal('out','A',np.array([.4]),np.array([True]),2)
    real,neutral,_,count=pair.predict('B',0,3)
    np.testing.assert_allclose(real,neutral,atol=1e-12,rtol=0)
    assert count==0
    pair.reveal('in','A',np.array([.9]),np.array([False]),3)
    real,neutral,_,count=pair.predict('B',0,4)
    np.testing.assert_allclose(real,neutral,atol=1e-12,rtol=0)
    assert count==1  # Clock preserved, missing coordinate supplies no signal.
