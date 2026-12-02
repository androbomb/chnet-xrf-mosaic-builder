#!/usr/bin/env python3
"""Standalone, reproducible exploratory registration on two provided MA-XRF tiles.

This is NOT a production registrator or a validation against ground truth.
All computations use original numeric data, not display images.
Requires numpy, tifffile and matplotlib (optional for PNG plots).
"""
from __future__ import annotations
import argparse, hashlib, json, platform, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import tifffile

DEFAULT_A = 'Ragazzo-triste_area1_altosx_38-90_calibrated.npz'
DEFAULT_B = 'Ragazzo-triste_area2_tris_altodx_38-90_calibrated.npz'


def ome_metadata(path: Path) -> dict:
    with tifffile.TiffFile(path) as f:
        root = ET.fromstring(f.ome_metadata)
    for elem in root.iter():
        if elem.tag.endswith('M') and elem.attrib.get('K') == 'meta':
            return json.loads(elem.text)
    raise ValueError('xrfraw OME MapAnnotation meta not found')


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def orientation(data: np.ndarray, transform: dict):
    out=np.rot90(data,int(transform['rot90']),axes=(0,1))
    if transform.get('flip_x',False):out=np.flip(out,axis=1)
    if transform.get('flip_y',False):out=np.flip(out,axis=0)
    return out


def spectral_features(data: np.ndarray, m: float, q: float, *, centres=(10.48,12.51,3.69,6.41), half_width=0.20):
    """Produce 2D maps by common keV windows, with channels selected by calibrated centre.
    Features are unnormalized counts; NCC handles per-feature affine intensity scale.
    """
    d=data.shape[-1]
    energy=m*np.arange(d)+q
    result={'total':data.sum(axis=2,dtype=np.float32)}
    for centre in centres:
        take=(energy>=centre-half_width) & (energy<=centre+half_width)
        if not np.any(take):raise ValueError(f'No energy channels in window {centre} keV')
        lo,hi=np.where(take)[0][[0,-1]]
        result[f'{centre:.2f}keV']=data[:,:,lo:hi+1].sum(axis=2,dtype=np.float32)
    return result


def overlap_slices(shape_a, shape_b, dx, dy):
    """dx,dy are B top-left relative to A; return matching ROI slices and area."""
    ha,wa=shape_a;hb,wb=shape_b
    x0=max(0,dx);x1=min(wa,dx+wb)
    y0=max(0,dy);y1=min(ha,dy+hb)
    if x0>=x1 or y0>=y1:return None
    return (slice(y0,y1),slice(x0,x1),slice(y0-dy,y1-dy),slice(x0-dx,x1-dx),(x1-x0)*(y1-y0))


def ncc(a,b,mask=None):
    if mask is not None:
        a=a[mask];b=b[mask]
    a=a.astype(np.float64,copy=False);b=b.astype(np.float64,copy=False)
    a=a-a.mean();b=b-b.mean()
    va=np.dot(a.ravel(),a.ravel());vb=np.dot(b.ravel(),b.ravel())
    if va<=1.e-9 or vb<=1.e-9:return float('nan')
    return float(np.dot(a.ravel(),b.ravel())/np.sqrt(va*vb))


def scores_at(feature_a,feature_b,dx,dy,keys,minimum_overlap=2500,mask_a=None,mask_b=None):
    ov=overlap_slices(next(iter(feature_a.values())).shape,next(iter(feature_b.values())).shape,dx,dy)
    if ov is None or ov[-1]<minimum_overlap:return None
    ya,xa,yb,xb,n=ov
    valid=None
    if mask_a is not None or mask_b is not None:
        valid=np.ones((ya.stop-ya.start,xa.stop-xa.start),dtype=bool)
        if mask_a is not None:valid &= mask_a[ya,xa]
        if mask_b is not None:valid &= mask_b[yb,xb]
        n=int(valid.sum())
        if n<minimum_overlap:return None
    vals=[ncc(feature_a[k][ya,xa],feature_b[k][yb,xb],valid) for k in keys]
    if not np.all(np.isfinite(vals)):return None
    return {'area':n,'score':float(np.mean(vals)),'by_feature':{k:float(v) for k,v in zip(keys,vals)}}


def search(a,b,base_xy,radius=32,keys=('total','10.48keV','12.51keV'),minimum_overlap=2500,mask_a=None,mask_b=None):
    matrix=np.full((2*radius+1,2*radius+1),np.nan,dtype=np.float32)
    rows=[]
    for sy in range(-radius,radius+1):
        for sx in range(-radius,radius+1):
            dx=int(base_xy[0]+sx);dy=int(base_xy[1]+sy)
            result=scores_at(a,b,dx,dy,keys,minimum_overlap,mask_a,mask_b)
            if result is None:continue
            matrix[sy+radius,sx+radius]=result['score']
            rows.append({'shift_xy':[sx,sy], 'relative_xy':[dx,dy],**result})
    rows.sort(key=lambda x:x['score'],reverse=True)
    return rows,matrix


def independent_maxima(rows,radius_px=5,how_many=8):
    selected=[]
    for item in rows:
        sx,sy=item['shift_xy']
        if all(max(abs(sx-x['shift_xy'][0]),abs(sy-x['shift_xy'][1]))>radius_px for x in selected):
            selected.append(item)
            if len(selected)>=how_many:break
    return selected


def spectral_cosine(a,b,dx,dy,n_samples=512):
    ov=overlap_slices(a.shape[:2],b.shape[:2],dx,dy)
    if ov is None:return None
    ya,xa,yb,xb,n=ov
    u=a[ya,xa].reshape(-1,a.shape[-1]);v=b[yb,xb].reshape(-1,b.shape[-1]);
    # deterministic spatial sample for reproducibility
    ids=np.linspace(0,len(u)-1,min(len(u),n_samples),dtype=int)
    u=u[ids].astype(np.float64);v=v[ids].astype(np.float64)
    # Square-root variance stabilization (Poisson-like counts).
    u=np.sqrt(u);v=np.sqrt(v)
    norms=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    cos=np.einsum('ij,ij->i',u,v)/np.maximum(norms,1e-12)
    return float(np.mean(cos)),float(np.std(cos)),len(cos)


def run(root: Path,outdir: Path,radius=32):
    outdir.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    p1=root/DEFAULT_A;p2=root/DEFAULT_B
    meta=ome_metadata(root/'mosaic_20261202.ome.tif')
    info=meta['provenance']['inputs'][:2]
    hashes=[sha256(p1),sha256(p2)]
    hash_ok=[hashes[i]==info[i]['sha256'] for i in range(2)]
    with np.load(p1) as z:a0=z['img']
    with np.load(p2) as z:b0=z['img']
    a=orientation(a0,info[0]['transform']);b=orientation(b0,info[1]['transform'])
    read_time=time.perf_counter()-start
    t0=time.perf_counter()
    fa=spectral_features(a,float(info[0]['applied_m']),float(info[0]['applied_q']))
    fb=spectral_features(b,float(info[1]['applied_m']),float(info[1]['applied_q']))
    feature_time=time.perf_counter()-t0
    base=(int(info[1]['transform']['x']-info[0]['transform']['x']),int(info[1]['transform']['y']-info[0]['transform']['y']))
    keys=('total','10.48keV','12.51keV')
    t0=time.perf_counter()
    rows,matrix=search(fa,fb,base,radius=radius,keys=keys)
    match_time=time.perf_counter()-t0
    baseline=scores_at(fa,fb,*base,keys=keys)
    top=independent_maxima(rows,5,8)
    t0=time.perf_counter()
    test_features=('3.69keV','6.41keV')
    for cand in top:
        cv=scores_at(fa,fb,*cand['relative_xy'],keys=test_features)
        cand['heldout_spatial_score']=None if cv is None else cv['score']
        spec=spectral_cosine(a,b,*cand['relative_xy'])
        cand['spectral_cosine_sqrt_count']=None if spec is None else list(spec)
        cand['overlap_fraction_of_smaller_tile']=round(cand['area']/min(a.shape[0]*a.shape[1],b.shape[0]*b.shape[1]),4)
    validation_time=time.perf_counter()-t0
    result={'dataset':{'A':DEFAULT_A,'B':DEFAULT_B,'shape_A':list(a.shape),'shape_B':list(b.shape),
              'sha256_match_provenance':hash_ok,'energy_calibration_A':[info[0]['applied_m'],info[0]['applied_q']],
              'energy_calibration_B':[info[1]['applied_m'],info[1]['applied_q']],
              'orientation_A':info[0]['transform'],'orientation_B':info[1]['transform'],
              'initial_relative_xy':list(base),'initial_overlap_pixels':baseline['area'] if baseline else 0},
           'method':{'search':'exact integer shift; Pearson NCC per feature on candidate-dependent intersection; exhaustive local grid',
               'train_features':list(keys),'heldout_features':list(test_features),'radius_pixels':radius,'minimum_overlap_pixels':2500,
               'spectral_check':'mean per-pixel sqrt(count) cosine, max 512 evenly spaced pixels; not a confidence probability'},
           'baseline':baseline,'candidates_scored':len(rows),'best_score_only':rows[0] if rows else None,
           'distinct_local_candidates':top,'timing_seconds':{'read_metadata_and_npz_and_hash':read_time,
              'construct_features':feature_time,'matching_only':match_time,'validation_top_candidates':validation_time},
           'environment':{'numpy':np.__version__,'platform':platform.platform()},
           'warning':'NO ground-truth alignment supplied. A higher NCC score does not establish a correct geometric registration.'}
    (outdir/'pair_results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    np.save(outdir/'ncc_score_landscape.npy',matrix)
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
        lo,hi=np.nanpercentile(matrix,[2,99])
        image=ax[0].imshow(matrix,origin='lower',extent=(-radius-.5,radius+.5,-radius-.5,radius+.5),aspect='equal',vmin=lo,vmax=hi)
        ax[0].set(xlabel='Delta x [px]',ylabel='Delta y [px]',title='NCC on 3 features (search ±%d px)'%radius)
        fig.colorbar(image,ax=ax[0],label='mean Pearson NCC')
        for item in top[:4]:
            x,y=item['shift_xy'];ax[0].plot(x,y,'o',mfc='none',mec='white',ms=10)
        # original total-count tile previews including black perimeters, not a validation image
        ax[1].imshow(np.log1p(fa['total']),origin='upper',alpha=.6,extent=(0,a.shape[1],a.shape[0],0))
        dx,dy=base
        ax[1].imshow(np.log1p(fb['total']),origin='upper',alpha=.5,extent=(dx,dx+b.shape[1],dy+b.shape[0],dy))
        ax[1].set(xlim=(min(0,dx)-4,max(a.shape[1],dx+b.shape[1])+4),ylim=(max(a.shape[0],dy+b.shape[0])+4,min(0,dy)-4),title='Initial A/B placement (total counts)',xlabel='x relative to A [px]',ylabel='y relative to A [px]')
        fig.savefig(outdir/'pair_diagnostics.png',dpi=180)
        plt.close(fig)
    except ImportError:
        pass
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--data-dir',type=Path,default=Path('/mnt/data'))
    cli.add_argument('--out',type=Path,default=Path('/mnt/data/ma_xrf_registration_evidence'))
    cli.add_argument('--radius',type=int,default=32)
    args=cli.parse_args()
    result=run(args.data_dir,args.out,args.radius)
    print('Dataset hash verified:',result['dataset']['sha256_match_provenance'])
    print('Timing:',result['timing_seconds'])
    print('Baseline:',result['baseline'])
    print('Top distinct candidates:')
    for x in result['distinct_local_candidates'][:6]:
        print(x['shift_xy'], 'NCC',round(x['score'],4),'area',x['area'],
              'heldout',None if x['heldout_spatial_score'] is None else round(x['heldout_spatial_score'],4),
              'spectral_cosine',None if x['spectral_cosine_sqrt_count'] is None else round(x['spectral_cosine_sqrt_count'][0],4))
