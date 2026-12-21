"""Offline part-scoped scoring for explicitly numbered composite answers."""
import re
from .protocol import final_answer
from .rewards import score_trajectory
from .scoring_v2 import answer_diagnostics

def score_composite(messages, qa, parents):
    metrics=score_trajectory(messages,qa)
    answer=final_answer(messages)
    if answer is None:
        return metrics, {'status':'invalid_final'}
    markers=list(re.finditer(r'(?:^|\s)\(([12])\)\s*',answer['answer']))
    if [m.group(1) for m in markers]!=['1','2']:
        metrics['answer_correct_proxy']=0.0
        return metrics, {'status':'needs_part_alignment_review'}
    texts=[answer['answer'][markers[i].end():markers[i+1].start() if i+1<len(markers) else len(answer['answer'])].strip() for i in range(2)]
    diagnostics=[answer_diagnostics(text,parent) for text,parent in zip(texts,parents)]
    metrics['answer_correct_proxy']=float(not answer['abstain'] and all(d['correct'] for d in diagnostics))
    return metrics, {'status':'scored','parts':diagnostics,'texts':texts}
