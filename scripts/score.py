import gzip
import csv, json, os, pathlib, tarfile, unicodedata, zipfile
from rapidfuzz.distance import Levenshtein
from collections import Counter, defaultdict
root=pathlib.Path('outputs')
data_root=pathlib.Path(os.environ.get('OPRB_DATA_DIR', 'data/OPRB'))
def norm(t): return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def main():
    refs={}
    markers={'##LTLine##','##LTFigure##'}
    for region in ('text','nontext'):
     with tarfile.open(data_root/'test'/region/'gt.tar.gz','r|gz') as f:
      for e in f:
       if not e.isfile() or not e.name.endswith('.txt'): continue
       words=[s.split('\t')[0].strip() for s in f.extractfile(e).read().decode('utf-8-sig').splitlines()]
       refs[(region,pathlib.Path(e.name).stem)]=norm(' '.join(w for w in words if w not in markers))
    assert len(refs)==9000 and sum(len(t.split()) for t in refs.values())==4740672
    csv.field_size_limit(15000000)
    out={}
    ex={}
    for model,pattern in [('Qwen',None),('RapidOCR','rapidocr-v5'),('OnnxTR','onnxtr-v3'),('Tesseract','tesseract'),('SmolVLM','smolvlm-rtx6000-v9-full')]:
     a=defaultdict(Counter); seen=set()
     if pattern:
      z=zipfile.ZipFile(root/model.lower()/'kaggle-output.zip')
      f=z.open(next(p for p in z.namelist() if p.endswith('/predictions.jsonl')))
      rows=(json.loads(l) for l in f)
     else:
      f=gzip.open('outputs/qwen/per_image_results.csv.gz','rt',encoding='utf-8-sig',newline='')
      rows=csv.DictReader(f)
     for r in rows:
      key=(r.get('region') or r['category'],r['sample_id'])
      assert key not in seen and r['status']=='ok'; seen.add(key)
      ref=refs[key]; pred=norm(r['prediction']); gt=ref.split(); hyp=pred.split()
      we=Levenshtein.distance(gt,hyp) if not pattern else r['word_edits']
      ce=Levenshtein.distance(ref,pred) if not pattern else r['char_edits']
      if pattern: assert (r['words'],r['chars'])==(len(gt),len(ref))
      match=(Counter(gt)&Counter(hyp)).total()
      kw=Counter(n=1,we=we,ce=ce,nw=len(gt),nc=len(ref),nh=len(hyp),hit=match,time=float(r.get('latency_s') or r['latency_sec']))
      groups=['all',key[0],key[1].split('__')[0]]
      if model=='SmolVLM': groups.append('cap' if r['hit_token_limit'] else 'under')
      for g in groups: a[g].update(kw)
      if 'infoingames_without_metric_arxiv_27_ori' in key[1] or 'infoingames_without_metric_arxiv_32_ori' in key[1]:
       case=ex.setdefault(key[1],{'ref':ref[:420]});case[model]=pred[:420]
     assert seen==refs.keys()
     f.close()
     if pattern:z.close()
     def scores(v):
      return [v['n']]+[round(n,3) for n in [100*v['we']/v['nw'],100*v['ce']/v['nc'],100*v['hit']/v['nh'],100*v['hit']/v['nw'],200*v['hit']/(v['nw']+v['nh']),v['time']/v['n']]]
     out[model]={g:scores(v) for g,v in a.items()}
     print(model,out[model]['all'],flush=True)
    (root/'scores.json').write_text(json.dumps(out,indent=2))
    (root/'cases.json').write_text(json.dumps(ex,indent=2))


if __name__ == '__main__':
    main()
