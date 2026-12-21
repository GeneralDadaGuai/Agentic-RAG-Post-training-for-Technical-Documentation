"""Isolated diagnostic: local-first, project-scoped web discovery and paged reading."""
import json,os,sys,hashlib,ipaddress,re
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import build_adaptive_dataset_v5 as b
from techrag.web_tools import WebTools,_transport
ROUTES={'hf-transformers':('hugging-face.cn','/docs/transformers/'),'hf-datasets':('hugging-face.cn','/docs/datasets/'),'hf-accelerate':('hugging-face.cn','/docs/accelerate/'),'hf-hub':('hugging-face.cn','/docs/huggingface_hub/'),'sentence-transformers':('sbert.net.cn','/'),'vllm':('vllm.hyper.ai','/docs/'),'sglang':('docs.sglang.com.cn','/'),'mcp':('mcp-docs.cn','/')}
OUT=ROOT/'outputs/related-docs-pilot-v1.5'
def allowed(url,product):
 p=urlsplit(url);host,path=ROUTES[product]
 return p.scheme=='https' and p.hostname==host and p.port in (None,443) and not p.username and p.path.startswith(path)
def ipv4_transport(url,**kw):
 kw['addresses']=tuple(sorted(kw['addresses'],key=lambda s:ipaddress.ip_address(s).version))
 return _transport(url,**kw)
def toolset(project,retriever,web,count,directory):
 from techrag.retrieval_v2 import make_tools
 local=make_tools(retriever,catalog='none');searched=False;cache={};seen_urls=set();turn_state={'local_observed':False}
 def search_docs(query:str,version:str='',product:str='')->str:
  """Search local indexed documentation first. Empty results do not prove absence.

  Args:
      query: Specific API or fact to retrieve.
      version: Exact local version, or empty to inspect available evidence.
      product: Project identifier; must match the current task.
  """
  nonlocal searched
  if product and product!=project:return json.dumps({'status':'error','error':'wrong_project','expected_product':project,'hint':'Use expected_product or leave product empty; do not guess aliases.'})
  searched=True;return local[0](query,version,project)
 def search_web(query:str,missing_evidence:str)->str:
  """Search this project's Chinese documentation only AFTER local evidence is insufficient. Never request search_docs and search_web together: wait for the local result before deciding. These are unofficial translations; never silently substitute versions. Explain the missing evidence. Snippets are navigation, not answer evidence.

  Args:
      query: Search terms, at most 80 characters; a project site filter is added automatically.
      missing_evidence: Concrete fact unavailable or outdated in the local observations.
  """
  if not searched or not turn_state['local_observed']:return json.dumps({'status':'error','error':'local_result_must_be_observed_in_previous_turn'})
  if not missing_evidence.strip():return json.dumps({'status':'error','error':'missing_evidence_reason_required'})
  host,path=ROUTES[project];q=f'site:{host}{path} '+query
  if len(q)>128:return json.dumps({'status':'error','error':'query_too_long'})
  r=web.search_web(q);r['results']=[x for x in r.get('results',[]) if allowed(x['url'],project)]
  r['results']=[{**x,'snippet':x.get('snippet','')[:180]} for x in r['results'][:5]]
  seen_urls.update(x['url'] for x in r['results']);r['status']='ok' if r['results'] else r.get('status') if r.get('status')=='error' else 'empty'
  r['missing_evidence']=missing_evidence;r['version_policy']='Verify the requested version in the body; otherwise state uncertainty. Local and web versions may differ.'
  b.append(directory/'fallback_decisions.jsonl',{'query':q,'missing_evidence':missing_evidence,'result_urls':[x['url'] for x in r['results']]})
  return json.dumps(r,ensure_ascii=False)
 def read_web(url:str,offset:str='0',find:str='')->str:
  """Read a discovered project page in bounded consecutive segments. Use next_offset to continue. A partial page cannot establish absence. Verify version before using claims.

  Args:
      url: Exact URL returned by search_web for this project.
      offset: Character offset returned as next_offset; initially 0.
      find: Optional exact keyword to locate within the fetched page, such as an API parameter.
  """
  if not allowed(url,project) or url not in seen_urls:return json.dumps({'status':'error','error':'undiscovered_or_wrong_project_url'})
  if url not in cache:
   r=web.read_web(url)
   if r.get('status')!='ok':return json.dumps(r)
   cache[url]=r['documents'][0]
  doc=cache[url];full=doc['text'];start=int(offset)
  if find:
   match=re.search(re.escape(find),full[start:],flags=re.IGNORECASE)
   position=start+match.start() if match else -1
   if position<0:return json.dumps({'status':'not_found_in_fetched_text','find':find,'full_fetch_truncated':doc['text_truncated'],'instruction':'This does not prove absence from the original page if fetch was truncated. Try another keyword or page.'})
   start=max(start,position-120)
  if start<0 or start>=len(full):return json.dumps({'status':'error','error':'offset_out_of_range'})
  text=full[start:start+4500]
  while count(text)>800:text=text[:max(1,len(text)*9//10)]
  end=start+len(text);sha=hashlib.sha256(text.encode()).hexdigest()
  segment={**doc,'text':text,'chunk_id':doc['doc_id']+':'+sha[:20],'text_sha256':sha,'text_tokens':count(text),'text_truncated':end<len(full) or doc['text_truncated'],'segment_start':start,'segment_end':end,'source_authority':'unofficial_translation','version_verified':False}
  b.append(directory/'observed_segments.jsonl',segment)
  segment={k:v for k,v in segment.items() if k in {'chunk_id','doc_id','title','text','url','source_type','text_truncated','segment_start','segment_end','source_authority'}}
  return json.dumps({'status':'ok','documents':[segment],'next_offset':str(end) if end<len(full) else None,'full_fetch_truncated':doc['text_truncated'],'evidence_limit':'This is a text segment. Do not claim that the whole page lacks a version or fact. If no version is requested, answer only the requested fact.'},ensure_ascii=False)
 search_docs.__doc__=search_docs.__doc__.replace('Project identifier; must match the current task.',f'Exact identifier for this task: {project}. Leave empty to use it automatically.')
 search_web.__doc__=search_web.__doc__.replace("this project's Chinese documentation",f"{project} documentation on {ROUTES[project][0]}{ROUTES[project][1]}")
 search_web.observe_local_result=lambda seen:turn_state.update(local_observed=seen)
 return [search_docs,local[1],search_web,read_web]