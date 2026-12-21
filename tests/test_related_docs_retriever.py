import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from related_docs_retriever import BoundedRetriever
from techrag.retrieval import select_evidence

def test_archival_metadata_does_not_discard_best_evidence():
 r=object.__new__(BoundedRetriever);r.count_tokens=len
 c={'chunk_id':'correct:0','doc_id':'correct','text':'Embedding models require --is-embedding.','product':'sglang','version':'v0.5.4','score':1.0,'license_record':'x'*5000}
 settings={'selector':'topk','top_k':1,'token_budget':500}
 assert select_evidence([c],'is-embedding',settings,len)==[]
 selected=select_evidence([r._preview(c)],'is-embedding',settings,len)
 assert selected[0]['chunk_id']=='correct:0'
 assert selected[0]['text']==c['text']
 assert selected[0]['version']=='v0.5.4'
 assert c['license_record']=='x'*5000 # archived source not mutated

def test_read_keeps_requested_chunk_instead_of_only_smaller_sibling():
 r=object.__new__(BoundedRetriever);r.count_tokens=len
 c={'chunk_id':'requested','doc_id':'doc','text':'evidence '*1000,'product':'p','version':'v1','license_record':'x'*5000}
 r.by_id={'requested':c}
 result=r.read('requested')['documents'][0]
 assert result['chunk_id']=='requested' and result['text_truncated']
 assert c['text'].startswith(result['text'])

def test_mcp_snapshot_alias_is_explicit_and_scoped(monkeypatch):
 from techrag.retrieval_v2 import RetrieverV2
 monkeypatch.setattr(RetrieverV2,'resolve_filter',lambda self,version,product:(version,product))
 r=object.__new__(BoundedRetriever);r.version_pairs={('mcp','2025-06-18 specification snapshot')}
 assert r.resolve_filter('2025-06-18','mcp')==('2025-06-18 specification snapshot','mcp')
 assert r.resolve_filter('2025-11-25','mcp')==('2025-11-25','mcp')
 assert r.resolve_filter('2025-06-18','other')==('2025-06-18','other')
