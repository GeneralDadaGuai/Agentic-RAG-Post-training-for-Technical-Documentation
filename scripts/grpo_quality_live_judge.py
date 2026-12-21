"""Frozen v2 judge adapter for real trajectories; persist before external scoring."""
import json,hashlib,os
from pathlib import Path
from agentic_grpo_reward_v2 import prepare_payload,score_review,judge_system
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/agentic-grpo-quality-v2/live-readiness'
def judge(task,messages):
 raw=OUT/'raw-trajectories';raw.mkdir(parents=True,exist_ok=True)
 record={'task_id':task['id'],'messages':messages};record_key=hashlib.sha256(json.dumps(record,sort_keys=True,ensure_ascii=False).encode()).hexdigest();(raw/(record_key+'.json')).write_text(json.dumps(record,ensure_ascii=False))
 payload,failure=prepare_payload(task,messages)
 if failure:return failure
 system=judge_system(task);key=hashlib.sha256(json.dumps([system,payload],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
 cache=OUT.parent/'reward-cache';cache.mkdir(exist_ok=True);f=cache/(key+'.json')
 if f.exists():decision=json.loads(f.read_text())
 else:
  from openai import OpenAI
  from build_adaptive_dataset_v5 import load_teacher_environment
  env=load_teacher_environment(ROOT,os.environ)
  response=OpenAI(api_key=env['TEACHER_API_KEY'],base_url=env['TEACHER_BASE_URL'],max_retries=0,timeout=180).chat.completions.create(model='deepseek-v4-pro',messages=[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],temperature=0,max_tokens=2400,extra_body={'thinking':{'type':'disabled'},'response_format':{'type':'json_object'}})
  with (OUT/'reward-usage.jsonl').open('a') as stream:stream.write(json.dumps({'key':key,'usage':response.usage.model_dump() if response.usage else None,'finish_reason':response.choices[0].finish_reason})+'\n')
  if response.choices[0].finish_reason!='stop':return {'reward':0.,'verdict':'INVALID','reason':'judge_incomplete','cache_key':key}
  try:decision=json.loads(response.choices[0].message.content)
  except ValueError:return {'reward':0.,'verdict':'INVALID','reason':'judge_json_invalid','cache_key':key}
  f.write_text(json.dumps(decision,ensure_ascii=False))
 try:return {**score_review(task,messages,decision),'cache_key':key}
 except ValueError as e:return {'reward':0.,'verdict':'INVALID','reason':str(e),'cache_key':key,'decision':decision}
