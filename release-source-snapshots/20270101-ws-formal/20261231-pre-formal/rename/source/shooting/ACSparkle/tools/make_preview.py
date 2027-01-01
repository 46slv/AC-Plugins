
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import subprocess,json
q=Path(__file__).resolve().parents[1];p=q/'proof';w,h=640,360
def read(path):return np.fromfile(path,np.float32).reshape(h,w,4)
Y,X=np.mgrid[0:h,0:w];v=Y/(h-1)
bg=np.stack([.010+.012*v,.014+.016*v,.024+.030*v],axis=-1).astype(np.float32)
def view(z):
 rgb=z[:,:,:3]+bg*(1-z[:,:,3:4]);rgb=np.maximum(rgb,0)
 # Display conversion only. Source data remain HDR Float/PMA.
 s=np.where(rgb<=.0031308,12.92*rgb,1.055*np.power(rgb,1/2.4)-.055)
 return Image.fromarray(np.clip(s*255+.5,0,255).astype(np.uint8),'RGB')
src=read(p/'preview-source.rgba32f');fs=[read(p/'preview-frames'/f'frame-{i}.rgba32f') for i in [0,10,24,40]]
font=ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',21);title=ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',28)
im=Image.new('RGB',(1320,810),'#151a25');dr=ImageDraw.Draw(im);dr.text((14,10),'AC Sparkle  |  Actual OFX output (PMA on dark background)',font=title,fill='white')
for n,arr,label in [(0,src,'Source: white circles'),(1,fs[0],'Sparkle: frame 0'),(2,fs[1],'Same highlights: frame 10'),(3,fs[2],'Same highlights: frame 24')]:
 x=10+n%2*655;y=51+n//2*378
 dr.text((x,y),label,font=font,fill='#dce4f0');im.paste(view(arr),(x,y+28))
im.save(p/'Sparkle-comparison.png')
rawframes=p/'view-frames';rawframes.mkdir(exist_ok=False)
for i in range(48):view(read(p/'preview-frames'/f'frame-{i}.rgba32f')).save(rawframes/f'frame-{i:03}.png')
subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-framerate','24','-i',str(rawframes/'frame-%03d.png'),'-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-an',str(p/'AC-Sparkle-silent-preview.mp4')],check=True)
stats={'frame0_vs_10_max':float(np.max(np.abs(fs[0]-fs[1]))),'frame0_vs_24_max':float(np.max(np.abs(fs[0]-fs[2]))),'source_visible':int(np.count_nonzero(src[:,:,3])),'glow_visible':int(np.count_nonzero(fs[0][:,:,3])),'source_alpha_max':float(src[:,:,3].max()),'output_alpha_max':float(fs[0][:,:,3].max()),'frames':48,'audio':False}
(p/'preview-receipt.json').write_text(json.dumps(stats,indent=2),'utf8');print(json.dumps(stats))
