"""Opt-in, versioned lexical rubric. Not a semantic entailment evaluator.

Preserve API punctuation and numeric boundaries. Context exemptions apply only
at the matched occurrence, never to every mention of a forbidden term.
"""
import re
import unicodedata

VERSION = 'lexical-v2'

def canonical(text):
    text = unicodedata.normalize('NFC', text).casefold().replace('`', '')
    text = text.translate(str.maketrans({'–': '-', '−': '-', '’': "'", '“': '"', '”': '"'}))
    return re.sub(r'\s+', ' ', text).strip()

def literal_pattern(term):
    value = canonical(term)
    if not value:
        raise ValueError('Empty scoring alias')
    # Do not match 6 inside 16, 0.6, 6.0, or a version/API identifier.
    numeric = bool(re.fullmatch(r'[\d.,]+', value))
    left = (r'(?<![\w.,])' if numeric else r'(?<!\w)') if value[0].isalnum() else ''
    right = (r'(?!\w|[.,]\d)' if numeric else r'(?!\w)') if value[-1].isalnum() else ''
    return left + re.escape(value).replace(r'\ ', r'\s*') + right

def answer_diagnostics(text, qa):
    text = canonical(text)
    groups = qa['answer_groups']
    missing = [group for group in groups if not any(re.search(literal_pattern(a), text) for a in group)]
    exceptions = qa.get('forbidden_contexts') or {}
    hits = []
    for term in qa.get('forbidden_answers', []):
        spans = [m.span() for pattern in (exceptions.get(term) or []) for m in re.finditer(pattern, text)]
        for match in re.finditer(literal_pattern(term), text):
            if not any(start <= match.start() and match.end() <= end for start, end in spans):
                hits.append(term)
                break
    return {'correct': bool(groups) and not missing and not hits,
            'missing_groups': missing, 'forbidden_hits': hits}
