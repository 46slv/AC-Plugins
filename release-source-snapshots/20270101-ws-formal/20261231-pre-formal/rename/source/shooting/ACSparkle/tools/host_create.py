from pathlib import Path
import DaVinciResolveScript as d,json,hashlib,shutil,time
q=Path.home()/'Documents/AC-Sparkle-CDS-20261230'; proof=q/'proof'; frames=q/'host-source'
frames.mkdir(exist_ok=True)
src=proof/'host-particles-fhd.png'
for i in range(1,25):
 dst=frames/f'particles_{i:04}.png'
 if not dst.exists():shutil.copyfile(src,dst)
 assert hashlib.sha256(dst.read_bytes()).hexdigest()==hashlib.sha256(src.read_bytes()).hexdigest()
r=d.scriptapp('Resolve'); assert r
pm=r.GetProjectManager(); prior=pm.GetCurrentProject()
assert prior.GetName() in ('Untitled Project','PSD2Fusion-Practical-CDS-QA-20261230') and not prior.IsRenderingInProgress()
assert pm.SaveProject()
assert pm.GotoRootFolder() is not False
folders=[x for x in pm.GetFolderListInCurrentFolder() or [] if str(x).lower() in ('agents-test','agent-test')]
assert len(folders)==1,folders
assert pm.OpenFolder(folders[0])
name='AC-Sparkle-CDS-Host-QA-20261230'
assert name not in (pm.GetProjectListInCurrentFolder() or [])
p=pm.CreateProject(name); assert p and p.GetName()==name
receipt={'name':name,'id':p.GetUniqueId(),'folder':folders[0]}
(proof/'host-project.json').write_text(json.dumps(receipt,indent=2))
for k,sub in [('perfCacheClipsLocation','host-cache'),('colorGalleryStillsLocation','host-gallery')]:
 x=q/sub; x.mkdir(exist_ok=True)
 assert p.SetSetting(k,str(x)) and Path(p.GetSetting(k)).resolve()==x.resolve(),k
wanted={'timelineResolutionWidth':'1920','timelineResolutionHeight':'1080','timelineFrameRate':'24','timelinePlaybackFrameRate':'24','colorScienceMode':'davinciYRGB','colorSpaceInput':'Rec.709 Gamma 2.4','colorSpaceTimeline':'Rec.709 (Scene)','colorSpaceOutput':'Rec.709 (Scene)','imageResizeMode':'bilinear','perfRenderCacheMode':'none','perfProxyMediaMode':'0','perfOptimisedMediaOn':'0','perfAutoRenderCacheEnable':'0'}
for k,v in wanted.items():
 got=p.GetSetting(k)
 if str(got)!=v and not (v=='24' and str(got)=='24.0'):
  ok=p.SetSetting(k,v); print('SETTING',k,ok,p.GetSetting(k),flush=True)
  assert ok,k
assert pm.SaveProject()
assert r.OpenPage('media')
mp=p.GetMediaPool(); pattern=str(frames/'particles_%04d.png')
out=mp.ImportMedia([{'FilePath':pattern,'StartIndex':1,'EndIndex':24}]) or []
if not out and not mp.GetRootFolder().GetClipList(): out=r.GetMediaStorage().AddItemListToMediaPool([{'media':str(frames/'particles_0001.png'),'startFrame':1,'endFrame':24}]) or []
media=[x for x in (mp.GetRootFolder().GetClipList() or []) if x.GetClipProperty('Frames')=='24' and x.GetClipProperty('File Path')]
assert len(media)==1,[(x.GetName(),x.GetClipProperty('Frames')) for x in mp.GetRootFolder().GetClipList()]
m=media[0]; assert m.GetClipProperty('Resolution')=='1920x1080'
t=mp.CreateEmptyTimeline('Sparkle and Circle Chain QA')
assert p.SetCurrentTimeline(t); assert r.OpenPage('edit')
start=t.GetStartFrame()
items=mp.AppendToTimeline([{'mediaPoolItem':m,'startFrame':0,'endFrame':23,'recordFrame':start,'mediaType':1}])
assert items and len(items)==1
item=items[0]; print('TIMELINE',start,item.GetStart(),item.GetEnd(),flush=True)
assert item.GetStart()==start and item.GetEnd()>=start+23
assert r.OpenPage('fusion')
c=item.GetFusionCompByIndex(1)
if not c:c=item.AddFusionComp()
assert c
mi=c.FindTool('MediaIn1'); mo=c.FindTool('MediaOut1')
assert mi and mo
def attrs(tool):return tool.GetAttrs()
def name(tool):return attrs(tool)['TOOLS_Name']
def input_ids(tool):return [x.GetAttrs().get('INPS_ID') for x in tool.GetInputList().values()]
def conn(tool,k):
 for i in tool.GetInputList().values():
  if i.GetAttrs().get('INPS_ID')==k:
   o=i.GetConnectedOutput();return name(o.GetTool()) if o else None
 raise RuntimeError(k)
def wire(a,k,b):
 a.ConnectInput(k,b.FindMainOutput(1))
 assert conn(a,k)==name(b),(name(a),k,name(b))
def make(reg,x,y):
 o=c.AddTool(reg,x,y)
 assert o and attrs(o)['TOOLS_RegID']==reg,reg
 return o
spark=make('ofx.com._46slv.animefx.sparkle.trial',2,0)
wire(spark,'Source',mi)
circle=make('ofx.com._46slv.animefx.circleparticles.trial',2,2)
if 'Source' in input_ids(circle):wire(circle,'Source',mi)
chain=make('ofx.com._46slv.animefx.sparkle.trial',4,2)
wire(chain,'Source',circle);wire(mo,'Input',chain)
settings={}
for key,node in [('spark',spark),('circle',circle),('chain',chain)]:
 out={}
 for i in node.GetInputList().values():
  a=i.GetAttrs(); k=a.get('INPS_ID')
  try:
   v=node.GetInput(k,0)
   if v is None or isinstance(v,(float,int,str,bool)):out[k]=v
  except:pass
 settings[key]={'name':name(node),'reg':attrs(node)['TOOLS_RegID'],'inputIDs':input_ids(node),'values':out}
assert pm.SaveProject()
receipt.update({'timeline':t.GetUniqueId(),'start':start,'itemStart':item.GetStart(),'itemEnd':item.GetEnd(),'mediaFrames':m.GetClipProperty('Frames'),'settings':{k:p.GetSetting(k) for k in wanted},'nodes':{'source':name(mi),'out':name(mo),'spark':name(spark),'circle':name(circle),'chain':name(chain)},'params':settings,'connections':{'spark':conn(spark,'Source'),'chain':conn(chain,'Source'),'out':conn(mo,'Input'),'circle':conn(circle,'Source') if 'Source' in input_ids(circle) else None}})
assert pm.ExportProject(receipt['name'],str(proof/'Sparkle-Circle-CDS-QA.drp'),True)
assert item.ExportFusionComp(str(proof/'Sparkle-Circle-CDS-QA.comp'),1)
(proof/'host-project.json').write_text(json.dumps(receipt,indent=2))
print('HOST_READY',json.dumps({'name':receipt['name'],'id':receipt['id'],'start':start,'nodes':receipt['nodes'],'connections':receipt['connections'],'params':settings}),flush=True)

