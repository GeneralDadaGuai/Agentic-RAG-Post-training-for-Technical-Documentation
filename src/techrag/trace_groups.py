"""Validate rank-ordered reward cohorts before assigning diagnostic identities."""
import hashlib
import json

def assign_group_metadata(packets, num_generations):
    if type(num_generations) is not int or num_generations<2:
        raise ValueError('num_generations must be an integer >=2')
    if not packets or [p['rank'] for p in packets]!=list(range(len(packets))):
        raise ValueError('Packets must be in contiguous rank order')
    identities={(p['run_id'],p['callback_index'],p['global_step']) for p in packets}
    if len(identities)!=1 or not packets[0]['run_id']:
        raise ValueError('Ranks disagree on run/callback/step identity')
    sizes=[len(p['prompt_keys']) for p in packets]
    if not sizes[0] or len(set(sizes))!=1:
        raise ValueError('Reward gather requires equal nonempty rank sizes')
    flat=[key for p in packets for key in p['prompt_keys']]
    if len(flat)%num_generations:
        raise ValueError('Incomplete generation group')
    output=[]
    for offset in range(0,len(flat),num_generations):
        keys=flat[offset:offset+num_generations]
        if not keys[0] or len(set(keys))!=1:
            raise ValueError('Mixed prompts within generation group')
        identity=[*next(iter(identities)),offset//num_generations,keys[0]]
        gid=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        output.extend({'group_id':gid,'group_slot':i,'group_size':num_generations,
                       'global_sample_index':offset+i} for i in range(num_generations))
    return [output[i*sizes[0]:(i+1)*sizes[0]] for i in range(len(packets))]
