"""Frozen paired live-tool diagnostic. No training, no answer repair, no model judge."""
import argparse,base64,gc,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
OUT=ROOT/'outputs/related-docs-sft-current-20261206-eval-v1'
PILOT=ROOT/'outputs/related-docs-sft-pilot-220-v1'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def append(p,v):
 with p.open('a') as f:f.write(json.dumps(v,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def hardware():
 result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
 gpu=result.returncode==0 and bool(result.stdout.strip()) and 'No devices' not in result.stdout
 return {'gpu_available':gpu,'gpu_inventory':result.stdout.strip(),'ready':gpu,'reason':None if gpu else 'No allocated GPU; cannot run Qwen3-8B.'}
def prepare():
 if (OUT/'plan.json').exists():verify();return
 OUT.mkdir(parents=True,exist_ok=True)
 snapshot=rows(PILOT/'snapshot.jsonl');test=[x for x in snapshot if x['split']=='test']
 assert len(test)==18 and {x['project'] for x in test}=={'mcp'}
 assert not {x['id'] for x in test}&set(read(PILOT/'train.ids.json'))
 assert not {x['id'] for x in test}&set(read(PILOT/'dev.ids.json'))
 assert not any(x.get('collection_scenario') for x in test),'Must reproduce each task gap index'
 public=[{k:x[k] for k in ('id','question','project')} for x in test]
 (OUT/'public_tasks.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in public))
 # Private reference trajectories are not consumed by run().
 (OUT/'private_references.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in test))
 chunks=[dict(x,split='test') for x in rows(ROOT/'outputs/adaptive-sft-pilot-v1/index-train/chunks.jsonl') if x['product']=='mcp']
 from techrag.retrieval import digest
 d=OUT/'index-test';d.mkdir(exist_ok=True)
 (d/'chunks.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in chunks))
 write(d/'manifest.json',{'schema_version':1,'corpus_sha256':digest(chunks),'count':len(chunks),'embedding_model':None})
 config=read(ROOT/'configs/related-docs-recollect-v1.json')['runtime']
 write(OUT/'runtime.json',config)
 rubric={'scope':'18 held-out MCP tasks; not broad-domain accuracy','review':'Manual evidence-grounded review after both arms; references are aids, not unquestioned truth. Review without policy identity where practical.','answer_pass':'Technical claims supported by observed evidence, correct requested version/scope; supported partial answers with explicit limitations and justified uncertainty may pass.','complete_resolution':'All requested public facts established, or genuinely missing private information correctly clarified. Partial/uncertain answers alone do not establish full resolution.','failures':['Unsupported factual claim','Citation does not support claim','Version substitution','Whole-page absence inferred from partial retrieval','Avoidable refusal despite adequate evidence','Missing/invalid final answer'],'report':['answer_pass n/18','complete_resolution n/18','mechanical_valid n/18','citation_exactness separately from semantic support','tool counts','HTTP errors','latency','paired wins/losses/ties'],'environment_errors':'Include in end-to-end denominator; separately flag affected questions. Never silently drop or retry failed tasks.'}
 write(OUT/'rubric.json',rubric)
 bound=['public_tasks.jsonl','private_references.jsonl','runtime.json','rubric.json','index-test/chunks.jsonl','index-test/manifest.json']
 code=['scripts/evaluate_related_docs_pilot.py','scripts/related_docs_tools_v4.py','scripts/related_docs_pilot_v1_7.py','scripts/related_docs_retriever.py','src/techrag/adaptive_agent.py','src/techrag/adaptive_protocol.py','src/techrag/protocol.py','src/techrag/web_tools.py','src/techrag/retrieval_v2.py']
 write(OUT/'plan.json',{'arms':['base','sft'],'tasks':18,'total_rollouts':36,'seed':20261129,'max_new_tokens':1200,'max_context_tokens':8192,'max_tool_calls':8,'web_requests_per_task':8,'maximum_web_tool_requests':288,'automatic_retries':0,'decoding':'greedy','model':str(ROOT/'models/Qwen3-8B'),'adapter':str(PILOT/'adapter'),'adapter_sha256':sha(PILOT/'adapter/adapter_model.safetensors'),'snapshot_sha256':sha(PILOT/'snapshot.jsonl'),'files':{n:sha(OUT/n) for n in bound},'code':{n:sha(ROOT/n) for n in code},'web_consistency':'Shared transport response cache for identical requests; novel requests fetched live. Different queries may return different evidence.','training_enabled':False})
 write(OUT/'readiness.json',hardware())
def verify():
 p=read(OUT/'plan.json')
 for n,h in p['files'].items():assert sha(OUT/n)==h,n
 for n,h in p['code'].items():assert sha(ROOT/n)==h,n
 for arm,info in p['adapters'].items():assert sha(Path(info['path'])/'adapter_model.safetensors')==info['sha256']
 return p
class SharedTransport:
 def __init__(self,directory,transport):self.directory=directory;directory.mkdir(exist_ok=True);self.transport=transport
 def __call__(self,url,**kw):
  body=kw.get('body') or b''
  if isinstance(body,str):body=body.encode()
  key=hashlib.sha256(url.encode()+b'\0'+kw.get('method','GET').encode()+b'\0'+body).hexdigest()
  path=self.directory/(key+'.json')
  if path.exists():
   r=read(path);return {'status':r['status'],'headers':r['headers'],'body':base64.b64decode(r['body'])}
  result=self.transport(url,**kw)
  write(path,{'status':result['status'],'headers':result['headers'],'body':base64.b64encode(result['body']).decode()})
  return result

def run():
 p=verify();ready=hardware();write(OUT/'readiness.json',ready)
 if not ready['ready']:raise RuntimeError(ready['reason'])
 from adaptive_sft_environment import load_search_environment
 os.environ.update(load_search_environment(ROOT,os.environ))
 for name in list(os.environ):
  if name.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(name)
 os.environ['NO_PROXY']='*';os.environ['no_proxy']='*'
 from techrag.adaptive_agent import VerifiedLocalBackend,run_adaptive_agent
 from techrag.web_tools import WebTools
 from related_docs_tools_v4 import toolset,ipv4_transport
 from related_docs_retriever import BoundedRetriever
 from transformers import set_seed
 from transformers.utils import get_json_schema
 import torch
 class OrderedBackend(VerifiedLocalBackend):
  def generate(self,messages,tools):
   for tool in tools:
    if hasattr(tool,'observe_local_result'):tool.observe_local_result(any(m.get('role')=='tool' and m.get('name')=='search_docs' for m in messages))
   return super().generate(messages,tools)
 config=read(OUT/'runtime.json');tasks=rows(OUT/'public_tasks.jsonl')
 transport=SharedTransport(OUT/'transport-cache',ipv4_transport)
 for arm in p['arms']:
  directory=OUT/arm;directory.mkdir(exist_ok=True)
  done={r['id'] for r in rows(directory/'results.jsonl')} if (directory/'results.jsonl').exists() else set()
  if len(done)==len(tasks):continue
  backend=OrderedBackend(p['model'],p['adapters'][arm]['path'] if arm!='base' else None,max_new_tokens=p['max_new_tokens'],max_context_tokens=p['max_context_tokens'])
  write(directory/'identity.json',backend.identity)
  count=lambda s:len(backend.tokenizer.encode(s,add_special_tokens=False))
  retriever=BoundedRetriever(OUT/'index-test',config['retrieval'],count_tokens=count)
  for i,t in enumerate(tasks):
   if t['id'] in done:continue
   d=directory/f'task-{i:02d}'
   if (d/'started.json').exists():raise RuntimeError('Interrupted reserved task needs explicit review, refusing automatic repeat')
   d.mkdir(exist_ok=True);write(d/'started.json',{'id':t['id']})
   cfg={**config['web'],'allowed_domains':['mcp-docs.cn'],'read_provider':'direct','max_requests':8,'max_results':8,'max_text_chars':200000,'max_text_tokens':None,'artifact_dir':str(d/'web')}
   web=WebTools(cfg,transport=transport);tools=toolset('mcp',retriever,web,count,d)
   backend.generations=[];set_seed(p['seed']+i)
   r=run_adaptive_agent(t['question'],backend,tools,max_tool_calls=p['max_tool_calls'],protocol_version='v2')
   r.update(id=t['id'],question=t['question'],tools=[get_json_schema(x) for x in tools],generation_metadata=backend.generations,http_requests=web.requests_made,web_evidence_manifest=web.manifest_records())
   write(d/'result.json',r);append(directory/'results.jsonl',r)
   write(OUT/'progress.json',{'arm':arm,'processed':i+1,'total_per_arm':len(tasks),'last_stop':r['stop_reason']})
   print(arm,i+1,t['id'],r['stop_reason'],flush=True)
  del backend;gc.collect();torch.cuda.empty_cache()
 summary={a:{'count':len(rows(OUT/a/'results.jsonl')),'mechanical_valid':sum(r['mechanical_validation']['valid'] for r in rows(OUT/a/'results.jsonl'))} for a in p['arms']}
 write(OUT/'rollout_complete.json',{'arms':summary,'semantic_scoring':'pending_manual_review','accuracy':None})
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','verify','run']);a=parser.parse_args()
 try:
  if a.mode=='prepare':prepare()
  elif a.mode=='verify':verify();print(json.dumps(hardware()))
  else:run()
 except Exception as e:
  write(OUT/'failure.json',{'phase':a.mode,'type':type(e).__name__,'message':str(e)});raise
