"""Portable generation only: OUR forms20/CISR/StyleDistance, no model fitting.

The adjacent style_rules.py preserves the original extraction/cleaning rules.
No previous vector cache, LOCAL_CLEANUP.json or author's absolute path is needed.
"""
from __future__ import annotations
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key,'1')
from pathlib import Path
import argparse,gzip,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'project/src'))
import numpy as np
import pandas as pd
from beyond_the_dyad.diplomacy import Processor
import style_rules as rules


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def pool_hidden(hidden, attention, torch):
    mask=attention.unsqueeze(-1)
    pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
    return torch.nn.functional.normalize(pooled,p=2,dim=1)


def embeddings(texts,author_valid,name,spec,batch,device,offline,cache):
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(1);torch.manual_seed(20261210)
    if device=='auto':device='mps' if torch.backends.mps.is_available() else 'cpu'
    if offline:
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    tokenizer=AutoTokenizer.from_pretrained(spec['repo_id'],revision=spec['revision'],cache_dir=str(cache),
                                           local_files_only=offline,trust_remote_code=False)
    model=AutoModel.from_pretrained(spec['repo_id'],revision=spec['revision'],cache_dir=str(cache),
          local_files_only=offline,trust_remote_code=False,dtype=torch.float32,add_pooling_layer=False).to(device).eval()
    unique=list(dict.fromkeys(texts));lookup={t:i for i,t in enumerate(unique)}
    lengths=np.array([len(ids) for ids in tokenizer(unique,truncation=False)['input_ids']])
    order=np.argsort(lengths,kind='stable');vectors=np.empty((len(unique),768),np.float32)
    for start in range(0,len(order),batch):
        rr=order[start:start+batch]
        tokenized=tokenizer([unique[i] for i in rr],padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
        with torch.inference_mode():
            result=pool_hidden(model(**tokenized).last_hidden_state,tokenized['attention_mask'],torch)
        if result.shape[1]!=768:raise ValueError(f'{name}: unexpected embedding dimension {result.shape[1]}')
        vectors[rr]=result.float().cpu().numpy()
        if start==0 or (start//batch)%50==0:
            print(json.dumps(dict(encoder=name,done=min(start+batch,len(order)),total=len(order),device=device)),flush=True)
    ix=np.array([lookup[t] for t in texts]);full=vectors[ix]
    valid=author_valid & (lengths[ix]<=512) & np.isfinite(full).all(axis=1)
    return full,valid,lengths[ix]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['check','generate'])
    p.add_argument('--data-dir',type=Path,default=ROOT/'datasets/diplomacy')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/style-vectors')
    p.add_argument('--representations',nargs='+',choices=['forms20','cisr','styledistance'],default=['forms20'])
    p.add_argument('--limit',type=int,help='Smoke test only; records subset in the manifest')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='cpu')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--model-cache',type=Path,default=ROOT/'.cache/huggingface')
    args=p.parse_args()
    if args.limit is not None and args.limit<1:p.error('--limit must be positive')
    if args.batch_size<1:p.error('--batch-size must be positive')
    for name in ['train','validation','test']:
        if not (args.data_dir/(name+'.jsonl')).is_file():
            p.error(f'Missing {args.data_dir/(name+".jsonl")}; supply the original Diplomacy JSONL directory with --data-dir')
    messages=Processor(args.data_dir).load()
    if args.limit:messages=messages.iloc[:args.limit].copy()
    ids=np.array([f'g{int(g)}-m{int(t)}' for g,t in zip(messages.game_id,messages.absolute_message_index)])
    assert len(set(ids))==len(ids)
    if args.command=='check':
        print(json.dumps(dict(messages=len(messages),games=int(messages.game_id.nunique()),dimensions=dict(forms20=20,cisr=768,styledistance=768),
                              first_ids=ids[:3].tolist(),network_calls=0,model_fits=0),indent=2));return
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Output is nonempty: use a fresh directory; existing results are never overwritten')
    out.mkdir(parents=True,exist_ok=True)
    records=[rules.extract(t) for t in messages.messages]
    counts=np.array([r['counts'] for r in records]);opportunities=np.array([r['opportunities'] for r in records])
    count_valid=np.array([r['count_valid'] for r in records]);valid=count_valid & (opportunities>0)
    values=np.divide(counts,opportunities,out=np.full_like(counts,np.nan),where=opportunities>0);values[~count_valid]=np.nan
    definitions=rules.definitions()
    (out/'forms20-definitions.json').write_text(json.dumps(definitions,ensure_ascii=False,indent=2)+'\n')
    meta=messages[['game_id','speakers','receivers','absolute_message_index','relative_message_index','years','seasons','messages']].copy()
    meta.insert(0,'message_id',ids);meta.insert(0,'row',np.arange(len(messages)));meta.to_csv(out/'messages.csv.gz',index=False)
    with gzip.open(out/'author-text.jsonl.gz','wt',encoding='utf-8') as stream:
        for i,r in enumerate(records):
            stream.write(json.dumps(dict(row=i,message_id=str(ids[i]),own_text=r['own_text'],flags=r['flags'],auxiliary=r['auxiliary']),ensure_ascii=False)+'\n')
    if 'forms20' in args.representations:
        folder=out/'forms20';folder.mkdir()
        np.savez_compressed(folder/'message-vectors.npz',values=values,counts=counts,opportunities=opportunities,
             count_valid=count_valid,value_valid=valid,message_ids=ids,row_indices=np.arange(len(ids)),axes=np.array([d['id'] for d in definitions]))
    encoders=json.loads((ROOT/'encoders.json').read_text())
    if any(name!='forms20' for name in args.representations):
        texts=[rules.mask_content(r['own_text']) for r in records]
        author_valid=np.array([bool(r['own_text'].strip()) and not bool(r['flags']['unresolved_quotations']) for r in records])
        for name in args.representations:
            if name=='forms20':continue
            vectors,mask,lengths=embeddings(texts,author_valid,name,encoders[name],args.batch_size,args.device,args.offline,args.model_cache)
            folder=out/name;folder.mkdir()
            np.savez_compressed(folder/(name+'-message-vectors.npz'),message_ids=ids,row_indices=np.arange(len(ids)),vectors=vectors,valid_rows=mask)
            np.savez_compressed(folder/'token-diagnostics.npz',token_lengths=lengths,max_sequence_length=512)
    manifest=dict(version='portable-style-generator-v1',rows=len(messages),full_corpus=args.limit is None,
        representations=args.representations,encoders=encoders,device=args.device,batch_size=args.batch_size,
        source_hashes=json.loads((ROOT/'source-map.json').read_text()),
        implementation_sha256={name:sha(ROOT/name) for name in ['generate_style_vectors.py','style_rules.py','encoders.json']},
        raw_hashes={n:sha(args.data_dir/(n+'.jsonl')) for n in ['train','validation','test']},
        caveats=['Rules and preprocessing match the original; re-encoding all cleaned texts replaces dependence on the old cache.',
                 'Embedding numeric values need not be bitwise identical across devices, dependency versions or batch shapes; preserve masks and evaluate on valid rows.'],
        output_hashes={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()},api_calls=0,cognitive_fits=0)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Generated',out,flush=True)


if __name__=='__main__':main()
