"""Fetch Qwen2.5 1.5B checkpoints from the official public source. Check LFS hashes."""
import argparse, concurrent.futures, hashlib, json, time, requests
from pathlib import Path

def save(repo,root,ref):
    api='https://huggingface.co/api/models/'+repo
    meta=requests.get(api+('/revision/'+ref if ref else '')+'?blobs=true',timeout=25)
    meta.raise_for_status()
    m=meta.json()
    sha=m['sha']
    dest=root/repo.split('/')[-1]
    dest.mkdir(parents=True,exist_ok=True)
    info={'repo':repo,'revision':sha,'files':{}}
    for f in sorted(m['siblings'],key=lambda s:s['size']):
        name=f['rfilename']
        if '/' in name or '\\' in name or not (name in ['config.json','generation_config.json','tokenizer.json','vocab.json','merges.txt','tokenizer_config.json','model.safetensors.index.json','special_tokens_map.json'] or name.endswith('.safetensors')): continue
        p=dest/name
        tmp=dest/(name+'.part')
        size=f['size']
        url=f'https://huggingface.co/{repo}/resolve/{sha}/{name}'
        if not p.exists():
            for i in range(12):
                offset=tmp.stat().st_size if tmp.exists() else 0
                if offset==size: break
                try:
                    with requests.get(url,stream=True,headers={'Range':f'bytes={offset}-','Accept-Encoding':'identity'} if offset else {'Accept-Encoding':'identity'},timeout=(20,90)) as r:
                        if r.status_code not in (200,206): raise ValueError(str(r.status_code)+' '+r.url.split('/')[2])
                        if r.status_code==206: assert r.headers.get('Content-Range','').startswith('bytes '+str(offset)+'-')
                        with tmp.open('ab' if r.status_code==206 else 'wb') as handle:
                            for chunk in r.iter_content(2**20):
                                handle.write(chunk)
                                if handle.tell()%(128*2**20)==0:print(repo, name,handle.tell(),size,flush=True)
                    if tmp.stat().st_size==size: break
                except Exception as error:
                    print(repo,name,offset,type(error).__name__,str(error).split('?')[0][:130],flush=True)
                    time.sleep(min(20,i*2+1))
            assert tmp.stat().st_size==size
            candidate=tmp
        else:
            candidate=p
        assert candidate.stat().st_size==size
        with candidate.open('rb') as handle: digest=hashlib.file_digest(handle,'sha256').hexdigest()
        if f.get('lfs'): assert digest==f['lfs']['sha256']
        else: assert hashlib.sha1(('blob '+str(size)+'\0').encode()+candidate.read_bytes()).hexdigest()==f['blobId']
        if candidate!=p:candidate.replace(p)
        info['files'][name]=dict(size=size,sha256=digest)
        print(repo,sha,name,'verified',flush=True)
    assert any(n.endswith('.safetensors') for n in info['files'])
    (dest/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf8')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    a.add_argument('--refs',nargs=2,default=[None,None])
    args=a.parse_args()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        fs=[pool.submit(save,'Qwen/Qwen2.5-1.5B'+s,args.root,ref) for s,ref in zip(['','-Instruct'],args.refs)]
        for job in fs:job.result()
