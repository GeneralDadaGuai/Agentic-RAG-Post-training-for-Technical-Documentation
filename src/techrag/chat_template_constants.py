"""Read installed TRL's literal protocol constants without importing its ML runtime."""
import ast
from functools import lru_cache
from importlib.metadata import distribution

@lru_cache(maxsize=1)
def qwen3_constants():
    path = distribution('trl').locate_file('trl/chat_template_utils.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = {'qwen3_schema', 'qwen3_training_chat_template'}
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    if set(values) != names or not isinstance(values['qwen3_schema'], dict) or not isinstance(values['qwen3_training_chat_template'], str):
        raise ValueError('Installed TRL protocol constants are not supported literals')
    return values['qwen3_schema'], values['qwen3_training_chat_template']
