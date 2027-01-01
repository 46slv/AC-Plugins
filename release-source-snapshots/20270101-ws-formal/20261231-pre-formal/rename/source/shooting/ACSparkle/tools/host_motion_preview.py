from pathlib import Path
import numpy as np,OpenEXR,json,hashlib,subprocess
from PIL import Image,ImageDraw,ImageFont
q=Path.home()/'Documents/AC-Sparkle-CDS-20261230';p=q/'proof'
r=json.loads((p/'host-motion-receipt.json').read_text())
files=sorted((p/'host-motion').glob('*.exr'));assert len(files)==r['frames']==23
dst=p/'AC-Circle-to-Sparkle-Resolve-silent.mp4'
process=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1280x720','-framerate','24','-i','-','-an','-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p',str(dst)],stdin=subprocess.PIPE)
font=ImageFont.truetype('arial.ttf',19);frames=[];last=None
for f,v in zip(files,r['files']):
 assert f.name==v['file'] and hashlib.sha256(f.read_bytes()).hexdigest()==v['sha256']
 a=OpenEXR.File(str(f)).channels()['RGBA'].pixels
 assert a.shape==(1080,1920,4) and np.isfinite(a).all()
 alpha=a[:,:,3:4]; rgb=a[:,:,:3]+np.array([.018,.024,.040],np.float32)*(1-alpha)
 rgb=np.power(np.clip(rgb,0,1),1/2.2)
 im=Image.fromarray(np.uint8(rgb*255+.5),'RGB').resize((1280,720),Image.Resampling.LANCZOS)
 draw=ImageDraw.Draw(im);draw.text((20,16),'AC Circle Particles  |  AC Sparkle',font=font,fill=(225,232,246))
 process.stdin.write(np.asarray(im).tobytes())
 frames.append({'alpha_nonzero':int((alpha>0).sum()),'zero_alpha_rgb_max':float(np.max(np.abs(a[:,:,:3][alpha[:,:,0]==0]))),'diff_from_previous':float(np.max(np.abs(a-last))) if last is not None else 0})
 last=a
process.stdin.close();assert process.wait()==0
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(dst)]))
assert len(probe['streams'])==1 and probe['streams'][0]['codec_type']=='video' and int(probe['streams'][0]['nb_frames'])==23
r.update({'preview':dst.name,'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'preview_frames':23,'preview_audio':False,'frame_measurement':frames})
(p/'host-motion-receipt.json').write_text(json.dumps(r,indent=2))
print('MOTION_OK',r['sha256'],min(x['alpha_nonzero'] for x in frames),max(x['alpha_nonzero'] for x in frames),max(x['zero_alpha_rgb_max'] for x in frames))

