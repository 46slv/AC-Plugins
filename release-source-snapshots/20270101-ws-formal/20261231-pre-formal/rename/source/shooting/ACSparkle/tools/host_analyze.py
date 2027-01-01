from pathlib import Path
import json,hashlib
import numpy as np, OpenEXR
from PIL import Image,ImageDraw,ImageFont
q=Path.home()/'Documents/AC-Sparkle-CDS-20261230'; p=q/'proof'
rows=json.loads((p/'host-render-receipts.json').read_text())
assert len(rows)==13
def file_sha(z):return hashlib.sha256(z.read_bytes()).hexdigest()
arr={}
for r in rows:
 f=q/r['file'];assert file_sha(f)==r['sha256']
 a=OpenEXR.File(str(f)).channels()['RGBA'].pixels
 assert a.dtype==np.float32 and a.shape==(1080,1920,4) and np.isfinite(a).all()
 arr[r['tag']]=a
def info(a):
 b=a[:,:,3];active=b>0;zero=~active
 return {'alpha_min':float(b.min()),'alpha_max':float(b.max()),'alpha_nonzero':int(active.sum()),'opaque':int((b==1).sum()),'rgb_max':float(a[:,:,:3].max()),'zero_alpha_rgb_max':float(np.abs(a[:,:,:3][zero]).max()) if zero.any() else 0,'rgb_minus_alpha_max':float((a[:,:,:3]-b[:,:,None]).max())}
def dif(a,b):
 a=arr[a];b=arr[b];x=np.abs(a-b)
 return {'bit_exact':bool(np.array_equal(a,b)),'max_abs':float(x.max()),'mean_abs':float(x.mean()),'changed_pixel':int((x.max(axis=2)>0).sum()),'alpha_difference_max':float(x[:,:,3].max()),'alpha_changed_pixel':int((x[:,:,3]>0).sum())}
def extension(a,b):
 x=arr[a];y=arr[b]
 return {'new_coverage':int(((x[:,:,3]==0)&(y[:,:,3]>0)).sum()),'alpha_decrease_pixels':int((y[:,:,3]<x[:,:,3]-1e-6).sum()),'opaque_alpha_max_difference':float(np.abs(y[:,:,3][x[:,:,3]==1]-1).max()) if (x[:,:,3]==1).any() else 0}
comparisons={f'{a} vs {b}':dif(a,b) for a,b in [('baseline','bypass'),('baseline','spark-t2'),('spark-t2','spark-t17'),('spark-t2','spark-repeat2'),('static-t2','static-t17'),('circle-t2','circle-t17'),('circle-t2','chain-t2'),('circle-t17','chain-t17'),('chain-t2','chain-repeat2'),('circle-t2','chain-bypass2')]}
receipt={'shape':[1080,1920,4],'render_jobs':len(rows),'images':{k:info(a) for k,a in arr.items()},'comparisons':comparisons,'coverage':{'spark':extension('baseline','spark-t2'),'circle_chain_2':extension('circle-t2','chain-t2'),'circle_chain_17':extension('circle-t17','chain-t17')},'render_wall_s':{r['tag']:r['seconds'] for r in rows},'note':'EXR exported with AlphaMode=1; numeric data is exported representation not inferred device association.'}
(p/'host-pixel-receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'comparisons':comparisons,'coverage':receipt['coverage'],'images':{k:receipt['images'][k] for k in ('baseline','spark-t2','circle-t2','chain-t2')}},indent=1))
# use opaque dark blue background for comparison; choose representation from known white source vs A
def vis(a,tag):
 alpha=np.clip(a[:,:,3:4],0,1)
 rgb=a[:,:,:3]
 if np.mean(np.abs(rgb[alpha[:,:,0]>0]-1))<.05: rgb=rgb*alpha
 # consistent dark display, no new processing in numeric receipts
 rgb=np.clip(rgb+np.array([.018,.024,.04],np.float32)*(1-alpha),0,1)
 rgb=np.power(rgb,1/2.2)
 return Image.fromarray(np.uint8(np.clip(rgb*255+.5,0,255)))
font=ImageFont.truetype('arial.ttf',24)
can=Image.new('RGB',(1360,870),(18,21,27));draw=ImageDraw.Draw(can)
draw.text((22,8),'Actual Resolve render | 1920 x 1080 float EXR',font=font,fill=(235,239,250))
for i,(key,label) in enumerate([('baseline','Input: static white highlights'),('spark-t2','AC Sparkle | frame 2'),('circle-t2','AC Circle Particles | frame 2'),('chain-t2','Circle -> Sparkle | frame 2')]):
 x=20+(i%2)*670;y=48+(i//2)*410
 draw.text((x,y),label,font=font,fill=(235,239,250))
 can.paste(vis(arr[key],key).resize((650,366),Image.Resampling.LANCZOS),(x,y+31))
can.save(p/'Sparkle-Circle-Resolve-comparison.png')
checks={'bypass_exact':comparisons['baseline vs bypass']['bit_exact'],'spark_effect':comparisons['baseline vs spark-t2']['changed_pixel']>0,'twinkle_effect':comparisons['spark-t2 vs spark-t17']['changed_pixel']>0,'seek_repeat_exact':comparisons['spark-t2 vs spark-repeat2']['bit_exact'],'static_exact':comparisons['static-t2 vs static-t17']['bit_exact'],'circle_motion':comparisons['circle-t2 vs circle-t17']['changed_pixel']>0,'chain_effect':comparisons['circle-t2 vs chain-t2']['changed_pixel']>0,'chain_repeat_exact':comparisons['chain-t2 vs chain-repeat2']['bit_exact'],'chain_bypass_exact':comparisons['circle-t2 vs chain-bypass2']['bit_exact']}
(p/'host-checks.json').write_text(json.dumps(checks,indent=2))
print('CHECKS',checks)

