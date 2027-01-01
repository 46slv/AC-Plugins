from pathlib import Path
import subprocess,json,hashlib,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent.parent/'proof';P.mkdir(exist_ok=True)
# 24 genuinely different RGBA frames at 1920x1080. Designed to be
# identifiable even after host color conversion and ProRes compression.
W,H=1920,1080;out=P/'AC-Posterize-Time-Source24F.mov'
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',220)
tx=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',60)
p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-video_size',f'{W}x{H}','-framerate','24','-i','-','-an','-c:v','prores_ks','-profile:v','4','-pix_fmt','yuva444p10le','-alpha_bits','16',str(out)],stdin=subprocess.PIPE)
for n in range(24):
 im=Image.new('RGBA',(W,H),(0,0,0,0));d=ImageDraw.Draw(im)
 rgb=(64+(n*31)%176,64+(n*53+15)%176,64+(n*79+40)%176)
 d.rounded_rectangle((130,170,1780,910),radius=130,fill=(*rgb,255))
 d.rounded_rectangle((800,240,1120,840),radius=75,fill=(20,30,50,255))
 d.text((850,410),str(n).zfill(2),font=font,fill=(255,255,255,255))
 d.text((160,80),'SOURCE FRAME  '+str(n).zfill(2),font=tx,fill=(220,220,220,255))
 # Pure numeric binary marker at fixed x regions, and a moving translucent element.
 for j in range(5):d.rectangle((170+j*118,690,260+j*118,790),fill=((250,250,250,255)if (n>>j)&1 else (10,10,10,255)))
 x=230+n*58;d.ellipse((x,310,x+150,460),fill=(22,240,100,128),outline=(255,255,255,255),width=5)
 # A narrow hard alpha edge and 50% coverage deliberately retained.
 d.rectangle((145,450,195,630),fill=(230,90,40,128))
 p.stdin.write(im.tobytes())
p.stdin.close();assert p.wait()==0
meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,codec_type','-of','json',str(out)]))
assert len(meta['streams'])==1 and meta['streams'][0]['nb_frames']=='24'
meta['sha256']=hashlib.sha256(out.read_bytes()).hexdigest();meta['size']=out.stat().st_size
(P/'fixture.json').write_text(json.dumps(meta,indent=2));print(meta)
