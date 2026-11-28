import gzip
import pathlib,sys,json,csv,tarfile,re,collections,zipfile,random,statistics
from collections import Counter,defaultdict
from rapidfuzz.distance import Levenshtein
root=pathlib.Path('outputs')
from score import data_root, norm
def get_rows(region,mode):
 with tarfile.open(data_root/'test'/region/f'{mode}.tar.gz','r|gz') as z:
  for e in z:
   if e.isfile() and e.name.endswith('.txt'):
    yield (region,pathlib.Path(e.name).stem),z.extractfile(e).read().decode('utf-8-sig').splitlines()
markers={'##LTLine##','##LTFigure##'}
refs={};visible={}; unique={}; 
for region in ['text','nontext']:
 for k,rows in get_rows(region,'gt'):
  tokens=[s.split('\t',1)[0].strip() for s in rows]; refs[k]=norm(' '.join(s for s in tokens if s not in markers))
 for k,rows in get_rows(region,'annots'):
  # Parse token from the left of the eight coordinates (tokens can contain spaces).
  toks=[]
  for s in rows:
   m=re.match(r'^(.*?)\s+[-+]?\d+(?:\s+[-+]?\d+){7}\s+\S+\s+\S+\s*$',s)
   if m and m[1].strip() not in markers:toks.append(m[1].strip())
   elif not m and s.strip(): raise ValueError(repr(s[:180]))
  words=Counter(refs[k].split()); ann=set(norm(' '.join(toks)).split()); uq={w for w,n in words.items() if n==1}
  unique[k]=uq-ann; visible[k]=uq&ann
assert len(visible)==9000
print('denominators',sum(map(len,unique.values())),sum(map(len,visible.values())),flush=True)
results={};paired={}; examples=[]
csv.field_size_limit(10000000)
for model,pattern in [('Qwen',None),('RapidOCR','rapidocr-v5'),('OnnxTR','onnxtr-v3'),('Tesseract','tesseract'),('SmolVLM','smolvlm-rtx6000-v9-full')]:
 a=Counter(); misses=Counter()
 if pattern:
  z=zipfile.ZipFile(root/model.lower()/'kaggle-output.zip'); f=z.open(next(x for x in z.namelist() if x.endswith('/predictions.jsonl'))); rows=(json.loads(l) for l in f)
 else:
  f=gzip.open('outputs/qwen/per_image_results.csv.gz','rt',encoding='utf-8-sig',newline='');rows=csv.DictReader(f)
 for r in rows:
  k=(r.get('region') or r['category'],r['sample_id']);gt=refs[k].split();p=norm(r['prediction']).split()
  ops=Levenshtein.editops(gt,p); d=Counter(x.tag for x in ops)
  if pattern:assert len(ops)==r['word_edits']
  a.update(d);a.update(n=len(gt), absent=len(unique[k]),kept=len(visible[k]),foundabs=len(unique[k].intersection(p)),foundkept=len(visible[k].intersection(p)))
  if model in ('Qwen','RapidOCR') and k[0]=='nontext':paired.setdefault(k,{})[model]=[len(ops),len(gt)]
  if model=='SmolVLM' and len(examples)<3 and k[0]=='nontext' and k[1].startswith('Through_Stamp') and len(gt)>200 and p and Counter(p).most_common(1)[0][1]>0.58*len(p):
   examples.append([k,gt[:16],p[:25],Counter(p).most_common(1),len(p)])
 results[model]=dict(a); f.close()
 if pattern:z.close()
 print(model,a,flush=True)
arr=[(v['Qwen'][0]-v['RapidOCR'][0],v['Qwen'][1]) for v in paired.values()]
rng=random.Random(24125066);boot=[]
for i in range(2000):
 s=rng.choices(arr,k=len(arr));boot.append(100*sum(x for x,y in s)/sum(y for x,y in s))
boot.sort();ci=[boot[49],boot[1949]];print(ci,examples,flush=True)
(root/'revision_stats.json').write_text(json.dumps(dict(models=results,ci=ci,examples=examples),indent=2))
