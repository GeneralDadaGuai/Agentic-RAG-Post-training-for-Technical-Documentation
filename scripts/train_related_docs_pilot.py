"""Bounded, offline diagnostic LoRA pilot; never promotes the campaign release."""
import argparse, collections, hashlib, json, os, sys, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from train_adaptive_sft import load_tokenizer, encode_checked

def write(p,x):
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(out):
 summary=json.loads((out/'summary.json').read_text())
 assert summary['snapshot_sha256']==sha(out/'snapshot.jsonl')
 assert summary['mechanical_or_provenance_failures']==0 and not summary['duplicate_question_groups']
 rows=[json.loads(l) for l in (out/'snapshot.jsonl').read_text().splitlines()]
 assert len(rows)==220 and len({r['id'] for r in rows})==220
 quarantined={json.loads(l)['id'] for l in (ROOT/'outputs/related-docs-total300/quality_quarantine.jsonl').read_text().splitlines()}
 assert not quarantined & {r['id'] for r in rows}
 tok=load_tokenizer(ROOT/'models/Qwen3-8B');audit={};encoded={};files={}
 for split in ('train','dev'):
  selected=[r for r in rows if r['split']==split]
  encoded[split]=[];audit[split]=[]
  for r in selected:
   item,check=encode_checked(r,tok,r['tools'],16384,protocol_version=r['protocol_version'])
   encoded[split].append(item);audit[split].append(check)
  path=out/(split+'.encoded.jsonl')
  path.write_text(''.join(json.dumps(x)+'\n' for x in encoded[split]));files[path.name]=sha(path)
  write(out/(split+'.ids.json'),[r['id'] for r in selected])
 config={'seed':20261128,'model':str(ROOT/'models/Qwen3-8B'),'epochs':2,'learning_rate':5e-5,'batch_size':1,'gradient_accumulation_steps':8,'max_length':16384,'lora':{'r':16,'lora_alpha':32,'lora_dropout':0.05,'target_modules':'all-linear'}}
 write(out/'config.json',config);write(out/'token_audit.json',audit)
 report={'scope':'user_authorized_diagnostic_pilot','main_training_eligible':False,'snapshot_sha256':sha(out/'snapshot.jsonl'),'config_sha256':sha(out/'config.json'),'files':files,'counts':dict(collections.Counter(r['split'] for r in rows)),'test_used_for_training_or_validation':False,'mask_verified':True,'truncated_rows':0,'tokens':{s:{'input':sum(x['input_tokens'] for x in a),'supervised':sum(x['assistant_tokens'] for x in a),'max':max(x['input_tokens'] for x in a)} for s,a in audit.items()},'limitations':['Candidate pool is not a formal release.','Semantic audit warnings remain; partial evidence-supported answers are allowed.','No clarification examples.','Validation loss does not establish live retrieval behavior quality.']}
 write(out/'preflight.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)

def train(out):
 import torch
 from datasets import Dataset
 from transformers import AutoModelForCausalLM,Trainer,TrainingArguments,TrainerCallback,set_seed
 from peft import LoraConfig,get_peft_model
 from techrag.training import SFTCollator
 p=json.loads((out/'preflight.json').read_text());c=json.loads((out/'config.json').read_text())
 assert sha(out/'config.json')==p['config_sha256'] and sha(out/'snapshot.jsonl')==p['snapshot_sha256']
 for name,digest in p['files'].items():assert sha(out/name)==digest
 assert not (out/'started.json').exists(),'Refuse duplicate training'
 write(out/'started.json',{'status':'loading_model','scope':p['scope'],'config':c})
 set_seed(c['seed']);tok=load_tokenizer(c['model'])
 data={s:Dataset.from_list([json.loads(l) for l in (out/(s+'.encoded.jsonl')).read_text().splitlines()]) for s in ('train','dev')}
 model=AutoModelForCausalLM.from_pretrained(c['model'],local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa')
 model.config.use_cache=False
 model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',**c['lora']))
 class Progress(TrainerCallback):
  def on_log(self,args,state,control,logs=None,**kwargs):
   write(out/'progress.json',{'step':state.global_step,'max_steps':state.max_steps,'epoch':state.epoch,'logs':logs})
 args=TrainingArguments(output_dir=str(out/'checkpoints'),num_train_epochs=c['epochs'],learning_rate=c['learning_rate'],per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=8,bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,logging_steps=1,warmup_steps=3,lr_scheduler_type='cosine',max_grad_norm=1.0,report_to='none',remove_unused_columns=False,dataloader_num_workers=0,seed=c['seed'],prediction_loss_only=True)
 trainer=Trainer(model=model,args=args,train_dataset=data['train'],eval_dataset=data['dev'],processing_class=tok,data_collator=SFTCollator(tok.pad_token_id),callbacks=[Progress()])
 before=trainer.evaluate(metric_key_prefix='baseline');write(out/'baseline_metrics.json',before)
 result=trainer.train();after=trainer.evaluate(metric_key_prefix='final')
 trainer.save_model(str(out/'adapter'));tok.save_pretrained(out/'adapter');trainer.save_state()
 assert (out/'adapter/adapter_model.safetensors').is_file()
 write(out/'complete.json',{'status':'completed','global_step':trainer.state.global_step,'baseline':before,'final':after,'training':result.metrics,'adapter_sha256':sha(out/'adapter/adapter_model.safetensors'),'main_training_eligible':False,'behavior_evaluation_completed':False})
 print('PILOT_COMPLETED',flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','train']);parser.add_argument('--out',default='outputs/related-docs-sft-pilot-220-v1');a=parser.parse_args();out=(ROOT/a.out).resolve()
 try:(prepare if a.action=='prepare' else train)(out)
 except Exception as exc:
  write(out/(a.action+'_failed.json'),{'type':type(exc).__name__,'message':str(exc)});raise
