from pathlib import Path
import DaVinciResolveScript as d,json,time,hashlib
q=Path.home()/'Documents/AC-Sparkle-CDS-20261230';p0=q/'proof'
e=json.loads((p0/'host-project.json').read_text());r=d.scriptapp('Resolve');pm=r.GetProjectManager();p=pm.GetCurrentProject()
assert p.GetUniqueId()==e['id'] and not p.IsRenderingInProgress()
t=p.GetCurrentTimeline();assert t.GetUniqueId()==e['timeline']
i=t.GetItemListInTrack('video',1)[0];c=i.GetFusionCompByIndex(1)
mo=c.FindTool(e['nodes']['out']);out=mo.FindMainInput(1).GetConnectedOutput().GetTool()
assert out.GetAttrs()['TOOLS_Name']==e['nodes']['chain']
outdir=p0/'host-motion';outdir.mkdir()
assert p.SetCurrentRenderMode(1) and p.SetCurrentRenderFormatAndCodec('exr','RGBFloatZIP')
start=e['start']; end=start+min(23,i.GetEnd()-i.GetStart()-1)
assert end-start>=22
cfg={'SelectAllFrames':False,'MarkIn':start,'MarkOut':end,'TargetDir':str(outdir),'CustomName':'Circle-Sparkle','ExportVideo':True,'ExportAudio':False,'ExportAlpha':True,'AlphaMode':1,'FormatWidth':1920,'FormatHeight':1080,'FrameRate':24.0,'PixelAspectRatio':'square','ReplaceExistingFilesInPlace':False}
assert p.SetRenderSettings(cfg); job=p.AddRenderJob();assert job
st=time.monotonic();assert p.StartRendering([job],False)
while p.IsRenderingInProgress() and time.monotonic()-st<60:time.sleep(.15)
if p.IsRenderingInProgress():p.StopRendering();raise RuntimeError('own motion render timeout')
elapsed=time.monotonic()-st
status=p.GetRenderJobStatus(job);fs=sorted(outdir.glob('*.exr'));assert status.get('JobStatus')=='Complete' and len(fs)==end-start+1,(status,len(fs))
receipt={'range':[start,end],'frames':len(fs),'fps':24,'wall_s':elapsed,'job_status':status,'files':[{'file':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in fs]}
(p0/'host-motion-receipt.json').write_text(json.dumps(receipt,indent=2))
assert pm.SaveProject()
print('CHAIN_MOTION',len(fs),elapsed,flush=True)

