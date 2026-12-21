"""Translate validated external judgments to v3, without lexical fallbacks."""
from .rewards_v3 import Review,input_hash

def to_reward_review(messages,rubric,judgment,*,reviewer,version):
    if judgment is None:
        return None
    facts=judgment.get('required_facts',[])
    n=len(rubric['required_facts'])
    if len(facts)!=n or any(type(f.get('index')) is not int for f in facts) or {f['index'] for f in facts}!=set(range(n)):
        raise ValueError('Fact indices must cover rubric exactly')
    for f in facts:
        for k in ('correct','supported_by_selected_quotes','supported_by_observed_documents'):
            if type(f.get(k)) is not bool:raise ValueError('Nonboolean fact flag')
    claims=judgment.get('claims',[])
    for c in claims:
        if not isinstance(c.get('text'),str) or not c['text'].strip():raise ValueError('Empty claim')
        for k in ('correct','supported'):
            if type(c.get(k)) is not bool:raise ValueError('Nonboolean claim flag')
    for k in ('major_error','claims_complete','abstain_decision_correct','explanation_valid'):
        if type(judgment.get(k)) is not bool:raise ValueError('Nonboolean judgment flag: '+k)
    search=judgment.get('search_adequate')
    if search is not None and type(search) is not bool:raise ValueError('Nonboolean search flag')
    status=judgment.get('status')
    if status not in ('reviewed','uncertain'):raise ValueError('Invalid review status')
    # Incomplete enumeration is unknown, not an unsupported claim or a zero reward.
    if not judgment['claims_complete'] or not claims or search is None:
        status='uncertain'
    # A quote cannot ground a fact contradicted by its enclosing observed document.
    if any(f['supported_by_selected_quotes'] and not f['supported_by_observed_documents'] for f in facts):
        status='uncertain'
    return Review(input_hash(messages,rubric),reviewer,version,status,
        tuple(f['correct'] and f['supported_by_selected_quotes'] and f['supported_by_observed_documents'] for f in sorted(facts,key=lambda f:f['index'])),
        tuple(c['correct'] and c['supported'] for c in claims),
        major_error=judgment['major_error'],abstention_appropriate=judgment['abstain_decision_correct'],
        explanation_valid=judgment['explanation_valid'],search_adequate=search is True)
