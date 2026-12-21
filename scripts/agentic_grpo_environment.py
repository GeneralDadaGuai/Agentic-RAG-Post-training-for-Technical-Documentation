"""Per-rollout native-TRL environment using current project tools."""
import json,uuid
from pathlib import Path

def make_environment(retriever, runtime, tokenizer, output, transport):
 from techrag.web_tools import WebTools
 from related_docs_tools_v4 import toolset
 from related_docs_pilot_v1_7 import ROUTES
 count=lambda s:len(tokenizer.encode(s,add_special_tokens=False))
 class Environment:
  def reset(self, project, **kwargs):
   self.directory=Path(output)/'environments'/uuid.uuid4().hex;self.directory.mkdir(parents=True)
   cfg={**runtime['web'],'allowed_domains':[ROUTES[project][0]],'read_provider':'direct','max_requests':8,'max_results':8,'max_text_chars':200000,'max_text_tokens':None,'artifact_dir':str(self.directory/'web')}
   self.web=WebTools(cfg,transport=transport);self.functions=toolset(project,retriever,self.web,count,self.directory);self.local_observed=False;self.local_pending=False;self.observed=set()
   return '\nTool routing context: exact project identifier is '+project+'. For search_docs product use this exact identifier or leave it empty. Use search_docs first and wait for its result before search_web. Tool summaries are navigation, not answer evidence.'
  def _begin_turn(self):
   self.local_observed=self.local_pending
  def search_docs(self,query:str,version:str='',product:str='')->str:
   """Search task-project local documentation. Args: query: missing fact; version: release; product: task project or empty."""
   result=self.functions[0](query,version,product)
   self.local_pending=True
   self.observed.update(d['chunk_id'] for d in json.loads(result).get('documents',[]))
   return result
  def read_document(self,chunk_id:str)->str:
   """Read local evidence. Args: chunk_id: exact previously observed chunk ID."""
   if chunk_id not in self.observed:return json.dumps({'status':'error','error':'local_chunk_not_previously_observed'})
   result=self.functions[1](chunk_id);self.observed.update(d['chunk_id'] for d in json.loads(result).get('documents',[]));return result
  def search_web(self,query:str,missing_evidence:str)->str:
   """Search approved site. Args: query: specific terms; missing_evidence: fact not established locally."""
   self.functions[2].observe_local_result(self.local_observed)
   return self.functions[2](query,missing_evidence)
  def read_web(self,url:str,offset:str='0',find:str='')->str:
   """Read discovered URL. Args: url: previously discovered URL; offset: continuation offset; find: body keyword."""
   return self.functions[3](url,offset,find)
 # Preserve complete schema docstrings used by Transformers parsing.
 import inspect
 descriptions={'search_docs':{'query':'Specific missing fact.','version':'Exact release or empty.','product':'Task project or empty.'},'read_document':{'chunk_id':'Exact previously observed local chunk ID.'},'search_web':{'query':'Specific search terms.','missing_evidence':'Missing fact after local retrieval.'},'read_web':{'url':'URL discovered by search_web.','offset':'Continuation offset or zero.','find':'Keyword to find in body.'}}
 for name,args in descriptions.items():
  getattr(Environment,name).__doc__=name+' tool.\n\nArgs:\n'+''.join('    '+k+': '+v+'\n' for k,v in args.items())
 return Environment
