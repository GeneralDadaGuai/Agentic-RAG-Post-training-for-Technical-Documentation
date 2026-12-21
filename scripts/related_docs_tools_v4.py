"""Bounded evidence delivery without rewriting previous turns or web citations."""
import json
from related_docs_pilot_v1_7 import toolset as original, ipv4_transport
POLICY=('Answer only claims supported by observed evidence. Never add remembered commands or API names. '
        'If local results do not support the requested fact, search the approved web site promptly instead of repeating local searches. '
        'A version-unverified translation cannot establish behavior for a requested release: report uncertainty and abstain if necessary. '
        'Never guess chunk IDs or increment suffixes; read_document accepts only an exact previously returned ID. Copy citation quotes exactly, preferably a short sentence without line breaks. '
        'Partial retrieval cannot prove absence from a whole page or corpus. Say the observed evidence does not establish a claim, not that the whole documentation lacks it. Never add unsupported technical guesses even with a disclaimer. Supported partial answers with explicit limits are valid; do not fabricate a complete answer. Keep the final answer concise. ')

def toolset(project,retriever,web,count,directory):
 base=original(project,retriever,web,count,directory)
 state={'tokens':0,'calls':0,'local_searches':0}
 def deliver(index,*args):
  state['calls']+=1
  if state['calls']>6 or state['tokens']>3400:
   return json.dumps({'status':'budget_limit','instruction':'Produce final JSON now from observed evidence; abstain if the requested fact/version is unsupported. No more tools.'})
  if index==0:
   state['local_searches']+=1
   if state['local_searches']>2:
    return json.dumps({'status':'local_search_limit','instruction':'Use search_web for the specific missing fact, or finish from observed evidence. Do not repeat local searches.'})
  payload=json.loads(base[index](*args))
  if index in (0,1):
   for doc in payload.get('documents',[]):
    text=doc.get('text','');original_text=text
    while count(text)>650:text=text[:max(1,len(text)*9//10)]
    doc['text']=text
    if text!=original_text:doc['text_truncated']=True
   payload['documents']=[{k:v for k,v in doc.items() if k in {'chunk_id','doc_id','title','text','url','product','version','source_type','text_truncated'}} for doc in payload.get('documents',[])]
  payload['remaining_tool_calls']=max(0,6-state['calls'])
  payload['answer_policy']='Cite observed evidence only; if the requested fact/version is unsupported, use web or abstain. Do not infer whole-page absence.'
  if state['calls']>=5:payload['finish_instruction']='Finish now if supported; otherwise make at most one necessary evidence call then give a bounded abstention.'
  encoded=json.dumps(payload,ensure_ascii=False)
  # No altered web excerpts: preserve segment hashes and continuation offsets.
  if state['tokens']+count(encoded)>4400:
   encoded=json.dumps({'status':'evidence_budget_limit','instruction':'Produce final JSON using already observed evidence; abstain if unsupported. No more tools.'})
  state['tokens']+=count(encoded)
  return encoded
 def search_docs(query:str,version:str='',product:str='')->str:
  """Search local documentation, at most twice before deciding whether web evidence is needed.

  Args:
      query: Specific missing fact or API name.
      version: Exact requested release, or empty.
      product: Exact project identifier, or empty for this task.
  """
  return deliver(0,query,version,product)
 def read_document(chunk_id:str)->str:
  """Read previously observed local evidence. Do not repeat a read that cannot answer the missing fact.

  Args:
      chunk_id: Exact chunk identifier already returned by local search.
  """
  return deliver(1,chunk_id)
 def search_web(query:str,missing_evidence:str)->str:
  """Search the approved project site after observing insufficient local evidence.

  Args:
      query: Specific missing fact to search.
      missing_evidence: What the actual local observations failed to establish.
  """
  return deliver(2,query,missing_evidence)
 def read_web(url:str,offset:str='0',find:str='')->str:
  """Read discovered webpage evidence. A translation with unknown version cannot prove a requested release's behavior.

  Args:
      url: Exact URL from this task's web search results.
      offset: Previously returned next_offset, or 0 initially.
      find: Optional exact keyword to locate in fetched text; use for long pages instead of reading unrelated introductory segments.
  """
  return deliver(3,url,offset,find)
 search_docs.__doc__+=f'\nTask project: {project}. '+POLICY
 search_web.__doc__+=POLICY
 search_web.observe_local_result=base[2].observe_local_result
 return [search_docs,read_document,search_web,read_web]
