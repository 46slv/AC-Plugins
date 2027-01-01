"""Bit-exact regression for Item219 CPU lookup and opaque-premul fast paths.

Supply fixed original d59fbe9e DLL and candidate DLL; neither is installed.
No GPU options are passed. On Windows host runners use below-normal priority.
Optional private plates are checked only against an existing accepted SHA manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from p2_olm_gate import make_aa_strip, make_alpha_image, make_synthetic, run_runner
from aaa_item219_gate import LEGACY

def fixtures():
    # Long same-color horizontal runs with different rows, interrupted extrema,
    # border-only changes, duplicate/manual approximate palette, HDR and alpha.
    # These exercise exact memo hits, repeated 5x5 translated neighborhoods,
    # a miss after a boundary, and the partial-alpha staging fallback.
    rng = np.random.default_rng(219)
    palette = rng.random((24, 3), dtype=np.float32)
    palette[:3] = [[0, 0, 0], [1, 1, 1], [.3, .3, .3]]
    img = np.ones((31, 83, 4), np.float32)
    for y in range(img.shape[0]):
        for x0, x1, k in [(0, 23, y%9), (23, 53, (y//9)%8), (53, 82, (y//4)%12)]:
            img[y, x0:x1, :3] = palette[k]
    img[:, 27, :3] = .1
    img[4:22, 28, :3] = .275
    img[-2, 46:57, :3] = .6
    img[0, 0, :3] = [-0.0, -0.5, 1.4]
    img[15, 52, :3] = [.01, .42, .69]
    alpha = img.copy()
    alpha[:, 15:19, 3] = np.array([0, .499, .5, .75], np.float32)
    noise = np.ones((29, 47, 4), np.float32)
    noise[..., :3] = palette[rng.integers(0, len(palette), noise.shape[:2])]
    nan_image = img.copy()
    nan_image[10, 9, :3] = [np.nan, np.inf, -np.inf]
    nan_image[11, 8, 3] = np.nan
    manual = [('numberOfColors', str(len(palette))), ('useAutoColors', '0')]
    manual += [(f'color{i+1}', ','.join(str(float(v)) for v in c)) for i,c in enumerate(palette)]
    return {'runs': img, 'alpha': alpha, 'many_colors': noise, 'nonfinite': nan_image}, manual

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for x in ('runner','baseline','candidate','v1','report'):
        p.add_argument('--'+x, type=Path, required=True)
    p.add_argument('--real-dir',type=Path)
    p.add_argument('--real-report',type=Path)
    p.add_argument('--quick',action='store_true',help='No previous V1 donor matrix; use only the fixed-candidate tests.')
    p.add_argument('--geometry-only',action='store_true',help='Only the staged/direct source and output geometry matrix.')
    a = p.parse_args()
    if bool(a.real_dir)!=bool(a.real_report):
        p.error('both real inputs and hash report required')
    original_run = subprocess.run
    if sys.platform=='win32':
        def quiet_run(*args, **kwargs):
            kwargs['creationflags']=kwargs.get('creationflags',0)|subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW
            return original_run(*args,**kwargs)
        subprocess.run=quiet_run
    receipts=[]
    def compare(name,src,params,depth,context, ref=None, ref_params=None, extra=None):
        data = src.copy()
        if context=='premul':
            # Exact on opaque input; use finite alpha before multiplication.
            data[...,:3] *= data[...,3:]
        meta,x=run_runner(a.runner,a.baseline if ref is None else ref,data,params if ref_params is None else ref_params,depth,context,extra)
        m,y=run_runner(a.runner,a.candidate,data,params,depth,context,extra)
        assert x.astype('<f4').tobytes() == y.astype('<f4').tobytes(), (name,params,depth,context)
        assert np.isfinite(y).all(), (name,'candidate nonfinite')
        receipts.append({'name':name,'depth':depth,'context':context,'output_sha256':hashlib.sha256(y.astype('<f4').tobytes()).hexdigest()})
    fs, manual=fixtures()
    # New opaque-premul direct writes must not change a partial render,
    # padded/negative source stride, nonzero origin or mixed output depth.
    for context in ('premul','unpremul'):
        for label, extra in [
            ('positive-stride',['--row-stride',str(83*16+208)]),
            ('negative-stride',['--row-stride',str(-(83*16+208))]),
            ('origin',['--origin','5,7']),
            ('partial-window',['--render-window','2,2,37,24']),
            ('larger-destination',['--dst-size','87,35']),
            ('float-to-byte',['--dst-bit-depth','byte'])]:
            # Geometry fixtures use in-range opaque values. The runner's
            # enlarged-image sentinel and outside-ROI values are compared too.
            data=np.clip(fs['runs'],0,1)
            compare('geometry/'+label,data,manual,'float',context,extra=extra)
    if a.geometry_only:
        a.report.write_text(json.dumps({'baseline_sha256':sha(a.baseline),
           'candidate_sha256':sha(a.candidate),'geometry_bitexact':len(receipts),
           'receipts':receipts},indent=2)+'\n','utf-8')
        print('Geometry exact pairs:',len(receipts))
        return 0
    for name,img in fs.items():
        depths=('float',) if name=='nonfinite' else ('float','byte','short')
        for depth in depths:
            for context in ('premul','unpremul'):
                for label,params in [('auto',[]),('manual',manual),('tolerance',[('autoColorTolerance','.018')]),('legacy',manual+LEGACY)]:
                    # Nonfinite handling is compared with the existing wrapper,
                    # which sanitizes these source samples. Only float tested.
                    compare(name+'/'+label,img,params,depth,context)
                if depth=='float':
                    compare(name+'/strength-half',img,manual+[('strength','.5')],depth,context)
    num_fixed=len(receipts)
    if not a.quick:
        # Preserve donor bit-exact legacy for original six fixtures × 3 depths × 2 alpha declarations.
        _, pal, variants=make_synthetic()
        srcs={'aa_strip':make_aa_strip(),'alpha_straight':make_alpha_image(False),'alpha_premul':make_alpha_image(True),**variants}
        from p2_olm_gate import palette_params
        params=palette_params(pal)
        for name in ('aa_strip','alpha_straight','alpha_premul','aa1_1px','aa2_3x3','aa3_5x5'):
            img=srcs[name]
            for depth in ('float','byte','short'):
                for context in ('premul','unpremul'):
                    # Keep the preexisting donor matrix source representation
                    # exactly (do not re-premultiply the existing fixtures).
                    _,x=run_runner(a.runner,a.v1,img,params,depth,context)
                    _,y=run_runner(a.runner,a.candidate,img,params+LEGACY,depth,context)
                    assert x.astype('<f4').tobytes()==y.astype('<f4').tobytes(),('V1',name,depth,context)
                    receipts.append({'name':'V1/'+name,'depth':depth,'context':context,'output_sha256':hashlib.sha256(y.astype('<f4').tobytes()).hexdigest()})
    num_v1=len(receipts)-num_fixed
    real_retained=0
    if a.real_dir:
        prior=json.loads(a.real_report.read_text('utf-8-sig'))
        expected={x['plate_sha256'] for x in prior['real'] if x['thin_pass'] and x['purity_pass'] and x['fragment_pass']}
        assert len(expected)==10
        found=set()
        for f in sorted(a.real_dir.glob('*.png')):
            h=sha(f)
            if h not in expected or h in found: continue
            found.add(h)
            data=np.asarray(Image.open(f).convert('RGBA'),np.float32)/np.float32(255)
            compare('real/'+h,data,[],'float','unpremul')
            compare('real-premul/'+h,data,[],'float','premul')
            real_retained+=1
        assert found==expected
    payload={'baseline_sha256':sha(a.baseline),'candidate_sha256':sha(a.candidate),
             'fixed_bitexact':num_fixed,'v1_bitexact':num_v1,'prior_real_plates_bitexact':real_retained,
             'receipts':receipts}
    a.report.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in payload.items() if k!='receipts'}))
    return 0
if __name__=='__main__':
    sys.exit(main())
