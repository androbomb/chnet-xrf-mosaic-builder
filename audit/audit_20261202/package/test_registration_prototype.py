"""Deterministic prototype tests (NO xrf_mosaic import required).

These verify only the standalone exploratory numeric implementation.
They do NOT replace the project's existing unit tests or browser E2E.
"""
import numpy as np
import benchmark_registration as R


def test_exact_known_shift_four_features():
    rng=np.random.default_rng(128)
    scene=rng.normal(size=(130,150)).astype(np.float32)
    # Features built from same random scene with distinct spatial contrast.
    full={'total':scene, '10.48keV':rng.normal(size=scene.shape).astype(np.float32),
          '12.51keV':rng.normal(size=scene.shape).astype(np.float32)}
    a={k:v[:95,:110] for k,v in full.items()}
    b={k:v[22:117,31:141] for k,v in full.items()}
    # B is located at (+31,+22) relative to A; user's initial guess is off.
    rows,_=R.search(a,b,(27,29),radius=10,minimum_overlap=1000)
    assert rows[0]['relative_xy']==[31,22]
    assert rows[0]['shift_xy']==[4,-7]
    assert rows[0]['score']>0.999


def test_zero_variance_rejected():
    a={'total':np.ones((60,60),dtype=np.float32)}
    b={'total':np.ones((60,60),dtype=np.float32)}
    rows,_=R.search(a,b,(0,0),radius=8,keys=('total',),minimum_overlap=100)
    assert not rows


def test_overlap_is_computed_from_acquisition_masks_not_counts():
    rng=np.random.default_rng(44)
    base=rng.normal(size=(48,50)).astype(np.float32)
    a={'total':base.copy()};b={'total':base.copy()}
    ma=np.ones((48,50),bool);mb=np.ones((48,50),bool)
    ma[:30,:]=False
    r=R.scores_at(a,b,0,0,['total'],minimum_overlap=100,mask_a=ma,mask_b=mb)
    assert r['area']==18*50
    assert abs(r['score']-1)<1e-10
    mb[-18:,:]=False
    assert R.scores_at(a,b,0,0,['total'],minimum_overlap=100,mask_a=ma,mask_b=mb) is None


def test_rotation_flip_user_made_only():
    a=np.arange(4*6*5,dtype=np.float32).reshape(4,6,5)
    for r in range(4):
        for fx in (False,True):
            for fy in (False,True):
                b=R.orientation(a,{'rot90':r,'flip_x':fx,'flip_y':fy})
                target=np.rot90(a,r,axes=(0,1))
                if fx:target=np.flip(target,1)
                if fy:target=np.flip(target,0)
                assert np.array_equal(b,target)


def test_spectral_features_common_kev():
    cube=np.arange(20,dtype=np.float32).reshape(1,1,20)
    f=R.spectral_features(cube,m=1,q=0,centres=(5.0,),half_width=1.0)
    assert float(f['5.00keV'][0,0])==4+5+6
    assert float(f['total'][0,0])==sum(range(20))
