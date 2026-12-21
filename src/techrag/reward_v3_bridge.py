"""Strict full-cohort v3 adapter with a single coordinating reviewer rank."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path

from .rewards_v3 import Review, assess_quality, input_hash, observation_cost, score_group
from .trace_groups import assign_group_metadata


class PendingSemanticReview(RuntimeError):
    """No reward or optimizer update is allowed for an unresolved cohort."""


class SemanticRewardError(RuntimeError):
    """A coordinated, safe failure reported identically to every rank."""


def decode_reward_metadata(value, expected_type):
    """Decode opaque Arrow columns, retaining compatibility with object inputs."""
    if isinstance(value, str):
        def unique_keys(pairs):
            result = {}
            for key, item in pairs:
                if key in result:
                    raise ValueError('Duplicate private reward metadata key')
                result[key] = item
            return result

        def invalid_constant(value):
            raise ValueError('Non-JSON private reward metadata constant')

        value = json.loads(value, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    if not isinstance(value, expected_type):
        raise ValueError('Invalid private reward metadata type')
    return value


def validate_rank_packets(packets, num_generations):
    """Validate cohort identity and inputs before spending any judge requests."""
    metadata = assign_group_metadata(packets, num_generations)
    flat = []
    for packet in packets:
        records = packet.get('records')
        if not isinstance(records, list) or len(records) != len(packet['prompt_keys']):
            raise ValueError('Record/key length mismatch')
        for key, record in zip(packet['prompt_keys'], records, strict=True):
            if not isinstance(record, dict) or key != record.get('prompt_key'):
                raise ValueError('Prompt identity mismatch')
            messages, rubric = record.get('messages'), record.get('rubric')
            if not isinstance(messages, list) or not messages or any(
                not isinstance(message, dict) or message.get('role') not in
                {'system', 'user', 'assistant', 'tool'} for message in messages
            ):
                raise ValueError('Conversational tool records required')
            if not isinstance(rubric, dict) or type(rubric.get('answerable')) is not bool:
                raise ValueError('A boolean answerability rubric is required')
            facts = rubric.get('required_facts')
            if not isinstance(facts, list) or any(not isinstance(fact, str) or not fact.strip() for fact in facts):
                raise ValueError('Invalid required fact rubric')
            if rubric['answerable'] and not facts:
                raise ValueError('Answerable tasks require facts')
            current_hash = input_hash(messages, rubric)
            if 'input_hash' in record and record['input_hash'] != current_hash:
                raise ValueError('Record input hash mismatch')
            if 'question' in record and (not isinstance(record['question'], str) or not record['question'].strip()):
                raise ValueError('Invalid question')
            if 'reference_evidence' in record:
                evidence = record['reference_evidence']
                if not isinstance(evidence, list) or any(
                    not isinstance(doc, dict) or not isinstance(doc.get('chunk_id'), str)
                    or not isinstance(doc.get('text'), str) for doc in evidence
                ):
                    raise ValueError('Invalid reference evidence')
            for name in ('reference_calls', 'reference_tokens'):
                value = record.get(name)
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                          or not math.isfinite(value) or value <= 0):
                    raise ValueError('Reference budgets must be finite and positive')
            flat.append(record)
    for start in range(0, len(flat), num_generations):
        cohort = flat[start:start + num_generations]
        for field in ('rubric', 'question', 'reference_evidence', 'reference_calls', 'reference_tokens'):
            if any(record.get(field) != cohort[0].get(field) for record in cohort):
                raise ValueError(f'{field} differs within prompt cohort')
    return flat, metadata


def score_rank_packets(packets, num_generations, reviews, encode, efficiency_weight=0.0):
    flat, metadata = validate_rank_packets(packets, num_generations)
    if not isinstance(reviews, dict):
        raise ValueError('Semantic reviews must be keyed by input hash')
    qualities, costs = [], []
    for record in flat:
        key = input_hash(record['messages'], record['rubric'])
        review = reviews.get(key)
        if isinstance(review, dict):
            review = Review(**review)
        if review is not None and not isinstance(review, Review):
            raise ValueError('Invalid semantic review object')
        quality = assess_quality(record['messages'], record['rubric'], review)
        if quality.base is None:
            raise PendingSemanticReview('Complete current semantic reviews required; no reward/optimizer step permitted')
        qualities.append(quality)
        costs.append(observation_cost(record['messages'], encode))
    rewards, groups = [], []
    for start in range(0, len(flat), num_generations):
        cohort = flat[start:start + num_generations]
        result = score_group(
            qualities[start:start + num_generations], costs[start:start + num_generations],
            [record['prompt_key'] for record in cohort],
            reference_calls=cohort[0].get('reference_calls'),
            reference_tokens=cohort[0].get('reference_tokens'),
            efficiency_weight=efficiency_weight,
        )
        rewards.extend(result['rewards'])
        groups.append(result)
    return {'rewards': rewards, 'groups': groups, 'metadata': metadata,
            'qualities': [asdict(quality) for quality in qualities], 'costs': costs}


def _append_log(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def trainer_class():
    """Factory keeps pure validation usable without GPU/trainer dependencies.

    Only rank zero invokes review_provider, then broadcasts rewards or a sanitized
    failure to every rank. Unknown reviews stop the whole generation batch before
    any of its gradients can be computed; they never become zero or NaN rewards.
    """
    from trl import GRPOTrainer
    from accelerate.utils import broadcast_object_list, gather_object
    import torch

    class ReviewedV3GRPOTrainer(GRPOTrainer):
        def __init__(self, *args, review_provider, run_id, efficiency_weight=0.0,
                     reward_log_dir=None, **kwargs):
            super().__init__(*args, **kwargs)
            if self.scale_rewards != 'none' or self.multi_objective_aggregation != 'sum_then_normalize':
                raise ValueError('v3 requires centered, non-std-normalized advantages')
            if len(self.reward_funcs) != 1 or self.reward_weights.tolist() != [1.0]:
                raise ValueError('v3 is a single, unit-weight reward')
            if not isinstance(run_id, str) or not run_id.strip():
                raise ValueError('A nonempty reward run identity is required')
            if not math.isfinite(efficiency_weight) or not 0 <= efficiency_weight <= 0.1:
                raise ValueError('efficiency_weight must be in [0, 0.1]')
            self.v3_review_provider = review_provider
            self.v3_run_id = run_id
            self.v3_callback_index = 0
            self.v3_efficiency_weight = efficiency_weight
            self.v3_reward_log_dir = reward_log_dir

        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            records, local_error = [], None
            try:
                if len(completion_ids_list) != len(inputs):
                    raise ValueError('Completion token count mismatch')
                for example, prompt, completion in zip(inputs, prompts, completions, strict=True):
                    if not isinstance(prompt, list) or not isinstance(completion, list):
                        raise ValueError('Conversational tool records required')
                    rubric = decode_reward_metadata(example['v3_rubric'], dict)
                    evidence = decode_reward_metadata(example['v3_reference_evidence'], list)
                    messages = prompt + completion
                    records.append({
                        'prompt_key': example['id'], 'question': example['question'],
                        'rubric': rubric, 'messages': messages,
                        'reference_evidence': evidence,
                        'input_hash': input_hash(messages, rubric),
                        'reference_calls': example.get('reference_calls'),
                        'reference_tokens': example.get('reference_tokens'),
                    })
            except Exception as exc:
                # Still enter the collective, so one bad rank cannot strand peers.
                local_error = type(exc).__name__
            packet = {
                'rank': self.accelerator.process_index, 'run_id': self.v3_run_id,
                'callback_index': self.v3_callback_index, 'global_step': self.state.global_step,
                'prompt_keys': [record['prompt_key'] for record in records],
                'records': records, 'error_type': local_error,
            }
            packets = gather_object([packet])
            self.v3_callback_index += 1
            count = self.num_generations if self.model.training else self.num_generations_eval
            payload = [None]
            if self.accelerator.is_main_process:
                try:
                    if self.v3_reward_log_dir:
                        _append_log(Path(self.v3_reward_log_dir) / 'reward-input-batches.jsonl', {
                            'run_id': self.v3_run_id, 'callback_index': packet['callback_index'],
                            'global_step': self.state.global_step,
                            'mode': 'train' if self.model.training else 'eval',
                            'packets': packets,
                        })
                    if any(item.get('error_type') for item in packets):
                        raise ValueError('Invalid local reward input')
                    validate_rank_packets(packets, count)
                    if not callable(self.v3_review_provider):
                        raise ValueError('The coordinating rank requires a semantic review provider')
                    reviews = self.v3_review_provider(packets)
                    result = score_rank_packets(
                        packets, count, reviews,
                        lambda text: self.processing_class.encode(text, add_special_tokens=False),
                        efficiency_weight=self.v3_efficiency_weight,
                    )
                    if self.v3_reward_log_dir:
                        _append_log(Path(self.v3_reward_log_dir) / 'reward-batches.jsonl', {
                            'run_id': self.v3_run_id, 'callback_index': packet['callback_index'],
                            'global_step': self.state.global_step,
                            'mode': 'train' if self.model.training else 'eval',
                            'efficiency_weight': self.v3_efficiency_weight,
                            'packets': packets, 'result': result,
                        })
                    payload[0] = {'ok': True, 'result': result}
                except Exception as exc:
                    payload[0] = {'ok': False, 'error_type': type(exc).__name__,
                                  'pending_review': isinstance(exc, PendingSemanticReview)}
                    if self.v3_reward_log_dir:
                        try:
                            _append_log(Path(self.v3_reward_log_dir) / 'reward-failures.jsonl', {
                                'run_id': self.v3_run_id, 'callback_index': packet['callback_index'],
                                'global_step': self.state.global_step, **payload[0],
                            })
                        except Exception:
                            # Preserve coordinated termination even when the log
                            # filesystem itself caused the original failure.
                            pass
            broadcast_object_list(payload, from_process=0)
            if not payload[0] or not payload[0].get('ok'):
                failure = payload[0] or {'error_type': 'MissingCoordinatorResult'}
                error_class = PendingSemanticReview if failure.get('pending_review') else SemanticRewardError
                raise error_class('Semantic reward batch stopped before update: ' + failure['error_type'])
            result = payload[0]['result']
            self.v3_last_group_diagnostics = result['groups']
            mode = 'train' if self.model.training else 'eval'
            qualities, groups = result['qualities'], result['groups']
            # GRPO/Trainer already logs grad_norm after optimizer preparation.
            # These are global-cohort quality diagnostics, identical on all ranks.
            if hasattr(self, '_metrics'):
                metrics = self._metrics[mode]
                n = len(qualities)
                successes = sum(quality['success'] for quality in qualities)
                metrics['v3/success_rate'].append(successes / n)
                metrics['v3/failure_rate'].append((n - successes) / n)
                metrics['v3/invalid_format_rate'].append(
                    sum(quality['status'] == 'invalid_format' for quality in qualities) / n)
                metrics['v3/quality_mean'].append(sum(quality['base'] for quality in qualities) / n)
                metrics['v3/executed_calls_mean'].append(sum(cost[0] for cost in result['costs']) / n)
                metrics['v3/observation_tokens_mean'].append(sum(cost[1] for cost in result['costs']) / n)
                varied = sum(max(group['rewards']) - min(group['rewards']) > 1e-12 for group in groups)
                metrics['v3/groups_with_reward_variance'].append(varied)
                metrics['v3/groups_zero_reward_variance'].append(len(groups) - varied)
                metrics['v3/groups_with_mixed_success'].append(
                    sum(0 < group['success_count'] < len(group['rewards']) for group in groups))
            return torch.tensor(result['rewards'], dtype=torch.float32, device=self.accelerator.device).unsqueeze(1)

    return ReviewedV3GRPOTrainer
