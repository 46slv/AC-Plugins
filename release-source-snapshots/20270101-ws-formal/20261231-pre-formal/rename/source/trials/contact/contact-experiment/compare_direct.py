"""Compare separate direct-host benchmark executable outputs and hashes."""
from pathlib import Path
import csv,json
d=Path(__file__).resolve().parent
files=['direct-perf-v12-final-4t.csv','direct-perf-v13-final-4t.csv','direct-perf-v13-final-8t.csv']
maps=[]
for f in files:
 with (d/f).open() as h: rows=list(csv.DictReader(h))
 maps.append({(r['width'],r['height'],r['radius'],r['scene'],r['path']):r for r in rows})
assert len(maps[0])==24 and all(maps[0].keys()==m.keys() for m in maps)
out=[]
for k,r in maps[0].items():
 assert r['hash']==maps[1][k]['hash']==maps[2][k]['hash'],k
 a,b,c=[float(m[k]['median_ms']) for m in maps]
 out.append({'dimensions':[int(k[0]),int(k[1])],'width':int(k[2]),'scene':k[3],'path':k[4],'v12_4t_ms':a,'v13_4t_ms':b,'v13_8t_ms':c,'hash':r['hash']})
 print(k,a,b,c)
(d/'direct-perf-results-final.json').write_text(json.dumps({'all_hash_equal':True,'rows':out},indent=2))
