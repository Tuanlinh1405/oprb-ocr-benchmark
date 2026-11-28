import gzip
import os,sys,pathlib,tarfile,zipfile,json,random,io,unicodedata,collections
os.environ['OMP_THREAD_LIMIT']='2'
root=pathlib.Path('outputs')
import tesserocr
from PIL import Image
from rapidfuzz.distance import Levenshtein
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
grp=collections.defaultdict(list); selected={};rng=random.Random(24125066)
with zipfile.ZipFile(root/'tesseract/kaggle-output.zip') as z:
 for l in z.open(next(x for x in z.namelist() if x.endswith('predictions.jsonl'))):
  r=json.loads(l);grp[r['region'],r['occlusion_kind']].append(r['sample_id'])
for g in sorted(grp):
 for k in rng.sample(sorted(grp[g]),3):selected[g[0],k]={}
print('engine',tesserocr.tesseract_version(),flush=True)
for region in ['text','nontext']:
 for mode in ['gt','img_gt','img']:
  with tarfile.open('data/OPRB/test/'+region+'/'+mode+'.tar.gz','r|gz') as z:
   for e in z:
    k=region,pathlib.Path(e.name).stem
    if k not in selected or not e.isfile():continue
    raw=z.extractfile(e).read()
    if mode=='gt':
     words=[l.split('\t')[0].strip() for l in raw.decode('utf-8-sig').splitlines()]
     selected[k][mode]=norm(' '.join(w for w in words if w not in {'##LTLine##','##LTFigure##'}))
    else:
     with Image.open(io.BytesIO(raw)) as im,tesserocr.PyTessBaseAPI(path=str(pathlib.Path("weights").resolve()),lang='eng',psm=tesserocr.PSM.AUTO,oem=tesserocr.OEM.LSTM_ONLY) as api:
      api.SetImage(im);selected[k][mode]=norm(api.GetUTF8Text())
out={}
for mode in ['img_gt','img']:
 c=collections.Counter()
 for r in selected.values():
  ref=r['gt'];p=r[mode]; c.update(nw=len(ref.split()),we=Levenshtein.distance(ref.split(),p.split()),nc=len(ref),ce=Levenshtein.distance(ref,p))
 out[mode]=[100*c['we']/c['nw'],100*c['ce']/c['nc']]
print(out,flush=True);(root/'clean_stats.json').write_text(json.dumps(out))
