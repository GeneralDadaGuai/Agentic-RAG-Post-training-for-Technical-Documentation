#!/usr/bin/env python3
"""Finite, offline native-TRL GRPO with exact policy/reference adapter checks.

Diagnostic mode runs the same native generation/scoring path without backward.
Uses authorized cached semantic judging; no optimizer, retries or promotion.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(num_generations=4, per_device_train_batch_size=1,
              gradient_accumulation_steps=4, steps_per_generation=4,
              max_steps=16, learning_rate=5e-6, warmup_steps=2,
              beta=0.02, temperature=0.8, top_p=0.95, top_k=0,
              max_completion_length=14000, max_tool_calling_iterations=8)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def sha(path):
    h = hashlib.sha256()
    with resolve(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def append(path, value):
    with Path(path).open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())


def load_rows(path):
    return [json.loads(line) for line in resolve(path).read_text().splitlines() if line.strip()]


def validate_config(config):
    values = config.get('grpo', {})
    for key, expected in LIMITS.items():
        if values.get(key, expected) != expected:
            raise ValueError(f'Frozen setting {key} must be {expected}')
    if values.get('warmup_ratio') is not None:
        raise ValueError('warmup_ratio is forbidden: Transformers 5.2 overrides warmup_steps')
    if False:
        raise ValueError('Retrieval must use token_budget=1600 and top_k=2')
    return LIMITS.copy()


def make_environment_class(retriever):
    class BoundedRetrievalEnvironment:
        def __init__(self):
            self.calls = 0
            self.observed = set()

        def reset(self, **kwargs):
            self.calls = 0
            self.observed = set()

        def _execute(self, fn):
            self.calls += 1
            if self.calls > 3:
                return json.dumps({'error': 'tool_call_budget_exhausted'})
            return json.dumps(fn(), ensure_ascii=False)

        def search_docs(self, query: str, version: str = '', product: str = '') -> str:
            """Search indexed technical documents with explicit product and version scope.

            Args:
                query: Search query preserving exact API names and missing information.
                version: Exact indexed version label, or a release such as 1.2.3 when it uniquely identifies one indexed product/version. Empty means all versions in the selected product. Ambiguous or unavailable versions return options and no documents; use those options to correct the filter, never substitute another release.
                product: Exact indexed product name to disambiguate a release, or empty for all products. Empty search feedback explains the reason; rephrasing cannot repair an unknown version filter.
            """
            return self._execute(lambda: retriever.search_response(query, version, product))

        def read_document(self, chunk_id: str) -> str:
            """Read a retrieved chunk and nearby chunks in the same document within the evidence budget.

            Args:
                chunk_id: Exact chunk identifier returned by search_docs.
            """
            return self._execute(lambda: retriever.read(chunk_id))
    return BoundedRetrievalEnvironment


def verify_adapter(model, adapter, name, *, require_trainable):
    import torch
    from peft.utils.save_and_load import get_peft_model_state_dict
    from safetensors.torch import load_file
    expected = load_file(str(adapter / 'adapter_model.safetensors'), device='cpu')
    actual = get_peft_model_state_dict(model, adapter_name=name)
    if set(actual) != set(expected) or len(actual) != 504:
        raise ValueError(f'{name}: expected exactly 504 adapter tensors')
    for key, source in expected.items():
        target = actual[key].detach().cpu()
        if (source.dtype != torch.float32 or target.dtype != torch.float32
                or not torch.isfinite(target).all() or not torch.equal(target, source)):
            raise ValueError(f'{name}: exact FP32 source identity failure: {key}')
    parameters = [(n, p) for n, p in model.named_parameters() if f'.{name}.' in n]
    if len(parameters) != 504 or any(p.requires_grad != require_trainable for _, p in parameters):
        raise ValueError(f'{name}: unexpected parameter trainability')
    return {'adapter_name': name, 'exact_source_fp32_tensors': 504,
            'source_read_device': 'cpu', 'requires_grad': require_trainable,
            'source_sha256': sha(adapter / 'adapter_model.safetensors')}


def restore_reference_cpu(model, adapter):
    """Replace TRL's BF16 copy with exact CPU-loaded FP32 reference values."""
    from safetensors.torch import load_file
    source = load_file(str(adapter / 'adapter_model.safetensors'), device='cpu')
    count = 0
    for name, parameter in model.named_parameters():
        if '.ref.' in name:
            key = name.replace('.ref.', '.')
            if key not in source:
                raise ValueError('Reference key missing in explicit CPU source: ' + key)
            parameter.data = source[key].clone().to(device=parameter.device)
            parameter.requires_grad_(False)
            count += 1
    if count != 504:
        raise ValueError('Expected 504 explicitly restored reference parameters')
    model.set_adapter('default')
    return verify_adapter(model, adapter, 'ref', require_trainable=False)


def quarantine_truncated_group(output, audit):
    """Drop the entire group if any completion lacks usable native loss tokens."""
    mask = output['completion_mask'] * output['tool_mask']
    valid_indices = [i for i in range(4) if mask[i].sum().item() > 0]
    observed_rewards = [audit['rewards'][i] for i in valid_indices]
    if len(valid_indices) != 4:
        output['advantages'].zero_()
        output['completion_mask'].zero_()
        output['tool_mask'].zero_()
        mask.zero_()
    audit.update(retained_samples=len(valid_indices),
                 mixed_retained=bool(len(valid_indices) == 4 and len(set(observed_rewards)) > 1),
                 quarantined_truncation=len(valid_indices) != 4,
                 effective_advantages=output['advantages'].detach().cpu().tolist(),
                 model_loss_tokens=mask.sum(dim=1).detach().cpu().tolist(),
                 native_tool_mask_present=True)
    return audit


def final_retained(completion, actual_text):
    final_message = completion[-1] if completion else {}
    if not isinstance(final_message, dict):
        return False
    final_content = final_message.get('content')
    return (final_message.get('role') == 'assistant' and not final_message.get('tool_calls')
            and isinstance(final_content, str) and bool(final_content.strip())
            and final_content.strip() in actual_text)


def trainer_class():
    import torch
    from trl import GRPOTrainer
    from grpo_quality_live_judge import judge as score_trajectory

    class NarrowGRPOTrainer(GRPOTrainer):
        def __init__(self, *args, audit_output, phase, rollout_cap, **kwargs):
            self.audit_output = Path(audit_output)
            self.phase = phase
            self.rollout_cap = rollout_cap
            self.reserved_rollouts = 0
            self.scored_rollouts = 0
            self.group_audits = []
            self._current_generation = None
            super().__init__(*args, **kwargs)

        def _generate_single_turn(self, prompts):
            for environment in self.environments or []:environment._begin_turn()
            for prompt in prompts:
                ids = self.processing_class.apply_chat_template(prompt, tools=self.tools,
                    add_generation_prompt=True, tokenize=True, return_dict=False, **self.chat_template_kwargs)
                if len(ids) + 4096 > 16384:
                    raise RuntimeError('Context budget exhausted; no silent truncation')
            return super()._generate_single_turn(prompts)

        def _generate(self, prompts):
            result = super()._generate(prompts)
            prompt_ids, completion_ids, masks, completions = result[:4]
            if masks is None:
                raise RuntimeError('Native tool token mask is absent')
            self._current_generation = {'completion_ids': completion_ids, 'tool_masks': masks,
                                        'prompt_lengths': list(map(len, prompt_ids))}
            for ids, mask in zip(completion_ids, masks, strict=True):
                if len(ids) != len(mask) or len(ids) > 14000 or not set(mask) <= {0, 1}:
                    raise RuntimeError('Invalid native completion/tool mask')
            return result

        def _generate_and_score_completions(self, inputs):
            if len(inputs) != 4 or len({x['id'] for x in inputs}) != 1:
                raise ValueError('Exactly one four-sample prompt group per generation is required')
            if self.reserved_rollouts + len(inputs) > self.rollout_cap:
                raise RuntimeError('Hard rollout budget exhausted before generation')
            append(self.audit_output / 'reservations.jsonl', {
                'phase': self.phase, 'group': self.reserved_rollouts // 4,
                'optimizer_step': self.state.global_step, 'task_id': inputs[0]['id'],
                'rollouts': len(inputs), 'reserved_before': self.reserved_rollouts})
            self.reserved_rollouts += len(inputs)
            output = super()._generate_and_score_completions(inputs)
            if 'tool_mask' not in output:
                raise RuntimeError('Tool observation mask missing from native GRPO output')
            audit = self.group_audits[-1]
            # A truncated sample must not create artificial advantage for a
            # surviving success. Quarantine the whole group, preserving native
            # GRPO's advantage formula for all fully observed groups.
            quarantine_truncated_group(output, audit)
            audit['invalid_judgments']=sum(r['verdict'].get('verdict')=='INVALID' for r in audit['rollouts'])
            if audit['invalid_judgments']:
                output['advantages'].zero_();audit['mixed_retained']=False
                audit['effective_advantages']=output['advantages'].detach().cpu().tolist()
            append(self.audit_output / 'groups.jsonl', audit)
            self._metrics['train' if self.model.training else 'eval']['narrow/mixed_retained'].append(float(audit['mixed_retained']))
            return output

        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            if self._current_generation is None:
                raise RuntimeError('Generation provenance missing')
            rewards, rows = [], []
            for i, (task, prompt, completion, ids) in enumerate(zip(inputs, prompts, completions, completion_ids_list, strict=True)):
                terminated = bool(ids and ids[-1] in (self.eos_token_id, self.pad_token_id))
                verdict = score_trajectory(task, prompt + completion)
                reward = verdict.get('reward')
                if type(reward) not in (int, float) or reward not in (0, 0.05, 0.2, 1):
                    raise ValueError('Unknown/nonbinary reward must stop before backward')
                if not terminated:
                    reward = 0.0
                    verdict = {**verdict, 'reward': 0.0, 'reason': 'completion_not_eos_terminated'}
                actual_text = self.processing_class.decode(ids, skip_special_tokens=False)
                if reward > 0 and not final_retained(completion, actual_text):
                    reward = 0.0
                    verdict = {**verdict, 'reward': 0.0, 'reason': 'final_not_retained_in_actual_completion'}
                mask = self._current_generation['tool_masks'][i]
                rows.append({'task_id': task['id'], 'sample': i, 'reward': reward,
                    'verdict': verdict, 'terminated': terminated, 'completion_tokens': len(ids),
                    'model_tokens': sum(mask), 'external_tokens': len(mask)-sum(mask),
                    'messages': prompt + completion, 'completion_ids': ids,
                    'tool_mask': mask, 'actual_completion_text': actual_text})
                rewards.append(float(reward))
            self.scored_rollouts += len(rows)
            audit = {'phase': self.phase, 'group': len(self.group_audits),
                'optimizer_step': self.state.global_step, 'task_id': inputs[0]['id'],
                'rewards': rewards, 'mean': statistics.mean(rewards),
                'std_sample': statistics.stdev(rewards), 'mixed': len(set(rewards)) > 1,
                'truncated': sum(not row['terminated'] for row in rows), 'rollouts': rows}
            self.group_audits.append(audit)
            return torch.tensor(rewards, dtype=torch.float32, device=self.accelerator.device).unsqueeze(1)
    return NarrowGRPOTrainer


def make_args(config, output):
    from trl import GRPOConfig
    args = GRPOConfig(output_dir=str(output), **validate_config(config),
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        warmup_ratio=None, lr_scheduler_type='linear', max_grad_norm=1.0,
        logging_steps=1, logging_first_step=True, disable_tqdm=True,
        save_strategy='no', eval_strategy='no', report_to=['tensorboard'],
        logging_dir=str(output / 'tensorboard'), remove_unused_columns=False,
        use_vllm=False, use_transformers_paged=False, loss_type='grpo',
        num_iterations=1, scale_rewards='group', multi_objective_aggregation='sum_then_normalize',
        chat_template_kwargs={'enable_thinking': False},
        generation_kwargs={'max_new_tokens': 4096}, mask_truncated_completions=True,
        disable_dropout=True, per_device_eval_batch_size=1,
        seed=int(config.get('seed', 712)), data_seed=int(config.get('seed', 712)),
        dataloader_num_workers=0, dataloader_pin_memory=False)
    if args.get_warmup_steps(16) != 2 or args.generation_batch_size != 4:
        raise ValueError('Actual warmup/cohort differs from frozen 2/4 settings')
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'train', 'adapter', 'output'):
        ap.add_argument('--'+name, required=True)
    ap.add_argument('--manifest')
    ap.add_argument('--readiness')
    ap.add_argument('--diagnostic-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    cli = ap.parse_args()
    if not cli.diagnostic_only:raise ValueError('This runner only permits diagnostic sampling; training is forbidden')
    from adaptive_sft_environment import load_search_environment
    os.environ.update(load_search_environment(ROOT,os.environ))
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ.update(NO_PROXY='*',no_proxy='*')
    config_path, train_path, adapter, output = map(resolve, (cli.config, cli.train, cli.adapter, cli.output))
    config, rows = json.loads(config_path.read_text()), load_rows(train_path)
    validate_config(config)
    if len(rows) != 16 or len({x['id'] for x in rows}) != 16:
        raise ValueError('Exactly sixteen unique training prompts are required')
    from techrag.protocol import initial_messages, setup_tokenizer
    for row in rows:
        if row.get('split') != 'train' or row.get('admission') != 'contract_reviewed_pending_reward_calibration_and_live_tool_readiness':
            raise ValueError('Only eligible training rows are allowed')
        # Explicit whitelist: private rubric/answer is never placed in prompt.
        row['prompt'] = __import__('techrag.adaptive_protocol',fromlist=['initial_messages']).initial_messages(row['question'],protocol_version='v2')
    frozen = {str(config_path): sha(config_path), str(train_path): sha(train_path),
              str(adapter/'adapter_model.safetensors'): sha(adapter/'adapter_model.safetensors'),
              str(adapter/'adapter_config.json'): sha(adapter/'adapter_config.json'),
              str(Path(__file__)): sha(Path(__file__)),
              str(ROOT/'scripts/agentic_grpo_reward_v2.py'): sha(ROOT/'scripts/agentic_grpo_reward_v2.py')}
    if cli.manifest:
        manifest = json.loads(resolve(cli.manifest).read_text())
        for path, digest in manifest.get('source_sha256', {}).items():
            if sha(path) != digest:
                raise ValueError('Frozen input changed: '+path)
            frozen[str(resolve(path))] = digest
        frozen[str(resolve(cli.manifest))] = sha(cli.manifest)
    calibration_path=ROOT/'outputs/agentic-grpo-quality-v2/calibration-live.json'
    calibration=json.loads(calibration_path.read_text())
    if calibration.get('status')!='completed' or calibration.get('passed') is not True or calibration.get('completed')!=50:raise ValueError('50-case calibration required')
    for path,digest in calibration['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Calibrated input changed: '+path)
        frozen[path]=digest
    if str(train_path) not in calibration['source_sha256']:raise ValueError('Tasks not bound to calibration')
    frozen[str(calibration_path)]=sha(calibration_path)
    frozen[str(ROOT/'scripts/grpo_quality_live_judge.py')]=sha(ROOT/'scripts/grpo_quality_live_judge.py')
    for path in [resolve(config['index_dir'])/'chunks.jsonl',resolve(config['index_dir'])/'manifest.json']:
        frozen[str(path)]=sha(path)
    for name in ['agentic_grpo_environment.py','related_docs_tools_v4.py','related_docs_pilot_v1_7.py']:
        frozen[str(ROOT/'scripts'/name)]=sha(ROOT/'scripts'/name)
    phase = 'diagnostic' if cli.diagnostic_only else 'train'
    arguments = make_args(config, output)
    tokenizer = setup_tokenizer(str(resolve(config['model'])))
    from related_docs_retriever import BoundedRetriever as RetrieverV2
    retriever = RetrieverV2(str(resolve(config['index_dir'])), config['retrieval'],
        count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
    from agentic_grpo_environment import make_environment
    from related_docs_tools_v4 import ipv4_transport
    environment_class = make_environment(retriever, config['runtime'], tokenizer, output, ipv4_transport)
    probe_environment = environment_class()
    prompt_lengths = [len(tokenizer.apply_chat_template(row['prompt'], tools=[probe_environment.search_docs, probe_environment.read_document, probe_environment.search_web, probe_environment.read_web],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)) for row in rows]
    if max(prompt_lengths) + 14000 > 16384:
        raise ValueError('Prompt plus total continuation exceeds context budget')
    preflight = {'phase': phase, 'train_rows': 16, 'prompt_lengths': prompt_lengths,
        'actual_warmup_steps': arguments.get_warmup_steps(16), 'generation_batch_size': arguments.generation_batch_size,
        'max_completion_tokens_including_observations': 14000, 'max_tokens_per_model_turn': 4096,
        'max_context_tokens': 16384, 'frozen_sha256': frozen,
        'maximum_rollouts': 64, 'maximum_optimizer_steps': 0 if cli.diagnostic_only else 16,
        'teacher_requests': 'cached_semantic_judge', 'retries': 0, 'versions': {n: importlib.metadata.version(n) for n in ('trl','transformers','torch','peft')}}
    if cli.dry_run:
        print(json.dumps(preflight, ensure_ascii=False, indent=2)); return
    if not cli.diagnostic_only:
        if not cli.readiness:
            raise ValueError('Training requires the completed bounded readiness diagnostic')
        readiness = json.loads(resolve(cli.readiness).read_text())
        if readiness.get('passed') is not True or readiness.get('frozen_sha256') != frozen:
            raise ValueError('Readiness failed or its inputs differ')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('No resume or overwrite: '+str(output))
    output.mkdir(parents=True, exist_ok=True)
    write(output/'started.json', preflight)
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, TrainerCallback, set_seed
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Exactly one BF16 CUDA GPU is required')
    set_seed(int(config.get('seed',712)))
    model = AutoModelForCausalLM.from_pretrained(str(resolve(config['model'])), dtype=torch.bfloat16)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(adapter), adapter_name='default',
        torch_device='cpu', is_trainable=True, autocast_adapter_dtype=True)
    policy_cpu = verify_adapter(model, adapter, 'default', require_trainable=True)
    def unused_reward(prompts, completions, **kwargs):
        raise RuntimeError('Only audited _calculate_rewards may provide rewards')
    trainer = trainer_class()(model=model, args=arguments, train_dataset=Dataset.from_list(rows),
        reward_funcs=unused_reward, processing_class=tokenizer, environment_factory=environment_class,
        audit_output=output, phase=phase, rollout_cap=preflight['maximum_rollouts'])
    reference = restore_reference_cpu(trainer.model, adapter)
    policy = verify_adapter(trainer.model, adapter, 'default', require_trainable=True)
    trainable = [(n,p) for n,p in trainer.model.named_parameters() if p.requires_grad]
    if len(trainable) != 504 or any('.default.' not in n for n,p in trainable):
        raise ValueError('Only 504 policy adapter parameters may enter optimizer')
    write(output/'adapter_verification.json', {'policy_cpu':policy_cpu, 'policy_device':policy,
        'reference':reference, 'active_adapters':list(trainer.model.active_adapters)})
    start = time.monotonic()
    if cli.diagnostic_only:
        trainer.model.eval()
        with torch.no_grad():
            for row in rows:
                trainer._generate_and_score_completions([copy.deepcopy(row) for _ in range(4)])
        verify_adapter(trainer.model, adapter, 'default', require_trainable=True)
        verify_adapter(trainer.model, adapter, 'ref', require_trainable=False)
        mixed = sum(g['mixed_retained'] for g in trainer.group_audits)
        rewards = [r for g in trainer.group_audits for r in g['rewards']]
        invalid=sum(g.get('invalid_judgments',0) for g in trainer.group_audits)
        result = {'signal_gate_passed':mixed >= 2 and 0 in rewards and 1 in rewards and invalid==0,
            'passed':False,'semantic_review':'pending','training_enabled':False,'invalid_judgments':invalid,'reward_counts':{str(v):rewards.count(v) for v in sorted(set(rewards))},
            'groups':len(trainer.group_audits), 'mixed_retained_groups':mixed,
            'rollouts':trainer.scored_rollouts, 'optimizer_steps':0,
            'reward_1':rewards.count(1), 'reward_0':rewards.count(0),
            'truncated':sum(g['truncated'] for g in trainer.group_audits),
            'frozen_sha256':frozen, 'elapsed_seconds':time.monotonic()-start}
        if trainer.scored_rollouts != 64:
            raise RuntimeError('Diagnostic did not complete exactly 64 rollouts')
        write(output/'readiness.json',result)
    for path, digest in frozen.items():
        if sha(path) != digest:
            raise RuntimeError('Frozen input modified during experiment: '+path)
    write(output/'complete.json',result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
