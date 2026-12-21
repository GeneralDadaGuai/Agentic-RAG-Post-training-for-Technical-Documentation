"""Apply evidence budgets to concise source previews, not archival metadata."""
import hashlib
from techrag.retrieval_v2 import RetrieverV2

class BoundedRetriever(RetrieverV2):
 def resolve_filter(self,version='',product=''):
  if product=='mcp' and version=='2025-06-18' and ('mcp','2025-06-18 specification snapshot') in self.version_pairs:
   return super().resolve_filter('2025-06-18 specification snapshot',product)
  return super().resolve_filter(version,product)
 def _preview(self,document,limit=550):
  keep={'chunk_id','doc_id','title','text','url','product','version','source_type','start','end','score'}
  row={k:v for k,v in document.items() if k in keep}
  original=row.get('text','');text=original
  while self.count_tokens(text)>limit:text=text[:max(1,len(text)*9//10)]
  row['text']=text;row['text_truncated']=text!=original
  return row
 def _scoped_candidates(self,query,pairs):
  return [self._preview(c) for c in super()._scoped_candidates(query,pairs)]
 def read(self,chunk_id):
  if chunk_id not in self.by_id:return {'error':'Unknown chunk_id'}
  return {'documents':[self._preview(self.by_id[chunk_id],700)]}
