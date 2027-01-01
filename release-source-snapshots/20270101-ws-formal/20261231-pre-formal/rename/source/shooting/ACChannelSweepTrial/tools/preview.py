from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
p=Path('proof')
def preview(name):
 a=np.fromfile(p/(name+'.rgba'),dtype='<f4').reshape(360,640,4)
 yy,xx=np.indices((360,640));base=np.where((xx//16+yy//16)%2==0,.12,.2).astype(np.float32)
 rgb=a[...,:3]+(1-a[...,3:])*base[...,None];rgb=np.maximum(rgb,0);rgb=rgb/(1+.30*rgb);rgb=np.power(np.clip(rgb,0,1),1/2.2)
 return Image.fromarray(np.uint8(rgb*255+.5))
can=Image.new('RGB',(1280,806),(23,25,28));draw=ImageDraw.Draw(can)
for n,(name,label) in enumerate([('source','Original cel / alpha'),('route','Channel Router / Swap R-B'),('alpha','Channel Router / Alpha gray'),('sweep','Light Sweep / finite soft band')]):
 x=(n%2)*640;y=(n//2)*403;draw.text((x+16,y+12),label,fill=(231,235,241));can.paste(preview(name),(x,y+36))
can.save(p/'preview.jpg',quality=92,subsampling=0)
