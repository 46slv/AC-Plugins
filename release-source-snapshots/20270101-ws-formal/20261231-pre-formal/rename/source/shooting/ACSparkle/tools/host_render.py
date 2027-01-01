from pathlib import Path
import DaVinciResolveScript as d,json,time,hashlib,math
q=Path.home()/'Documents/AC-Sparkle-CDS-20261230'; proof=q/'proof'
e=json.loads((proof/'host-project.json').read_text()); r=d.scriptapp('Resolve');pm=r.GetProjectManager();p=pm.GetCurrentProject()
assert p.GetUniqueId()==e['id'] and not p.IsRenderingInProgress()
t=p.GetCurrentTimeline(); assert t.GetUniqueId()==e['timeline']
item=t.GetItemListInTrack('video',1)[0]; c=item.GetFusionCompByIndex(1); assert c
N={k:c.FindTool(v) for k,v in e['nodes'].items()}
assert all(N.values())
def conn(tool,k):
 for i in tool.GetInputList().values():
  if i.GetAttrs().get('INPS_ID')==k:
   o=i.GetConnectedOutput();return o.GetTool().GetAttrs()['TOOLS_Name'] if o else None
 raise RuntimeError(k)
def route(k):
 N['out'].ConnectInput('Input',N[k].FindMainOutput(1));assert conn(N['out'],'Input')==e['nodes'][k]
def setp(k,v,ps):
 for a,b in ps.items():
  N[k].SetInput(a,b);assert math.isclose(N[k].GetInput(a,0),b,abs_tol=1e-6),(k,a,b)
def settings(k,mix=1,hz=.85):
 if k in ('spark','chain'):setp(k,None,{'mix':mix,'twinkleHz':hz})
rows=[]
cases=[('baseline','source',2,1,.85),('bypass','spark',2,0,.85),('spark-t2','spark',2,1,.85),('spark-t17','spark',17,1,.85),('spark-repeat2','spark',2,1,.85),('static-t2','spark',2,1,0),('static-t17','spark',17,1,0),('circle-t2','circle',2,1,.85),('circle-t17','circle',17,1,.85),('chain-t2','chain',2,1,.85),('chain-t17','chain',17,1,.85),('chain-repeat2','chain',2,1,.85),('chain-bypass2','chain',2,0,.85)]
for tag,k,fr,mix,hz in cases:
 assert p.GetUniqueId()==e['id'] and not p.IsRenderingInProgress()
 route(k);settings(k,mix,hz);assert pm.SaveProject()
 outdir=proof/'host-exr'/tag;outdir.mkdir(parents=True)
 assert p.SetCurrentRenderMode(1) and p.SetCurrentRenderFormatAndCodec('exr','RGBFloatZIP')
 cfg={'SelectAllFrames':False,'MarkIn':e['start']+fr,'MarkOut':e['start']+fr,'TargetDir':str(outdir),'CustomName':tag,'ExportVideo':True,'ExportAudio':False,'ExportAlpha':True,'AlphaMode':1,'FormatWidth':1920,'FormatHeight':1080,'FrameRate':24.0,'PixelAspectRatio':'square','ColorSpaceTag':'Same as Project','GammaTag':'Same as Project','ReplaceExistingFilesInPlace':False}
 assert p.SetRenderSettings(cfg);job=p.AddRenderJob(); assert job
 st=time.monotonic();assert p.StartRendering([job],False)
 while p.IsRenderingInProgress() and time.monotonic()-st<50:time.sleep(.15)
 if p.IsRenderingInProgress():p.StopRendering();raise RuntimeError('own job timeout '+tag)
 status=p.GetRenderJobStatus(job);fs=list(outdir.glob('*.exr'));elapsed=time.monotonic()-st
 assert status.get('JobStatus')=='Complete' and len(fs)==1,(tag,status,len(fs))
 f=fs[0]
 row={'tag':tag,'route':k,'frame':fr,'mix':mix,'hz':hz,'job':job,'status':status,'seconds':elapsed,'file':str(f.relative_to(q)),'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
 rows.append(row);(proof/'host-render-receipts.json').write_text(json.dumps(rows,indent=2))
 print('RENDER',tag,fr,round(elapsed,3),f.stat().st_size,flush=True)
settings('spark');settings('chain');route('chain');assert pm.SaveProject()
assert pm.ExportProject(e['name'],str(proof/'Sparkle-Circle-CDS-QA-final.drp'),True)
assert item.ExportFusionComp(str(proof/'Sparkle-Circle-CDS-QA-final.comp'),1)
print('HOST_13_JOBS_COMPLETE',flush=True)

