import pathlib,json,subprocess,sys,time,hashlib,os
from scripts.run_mac_config_queue import write,publish
ROOT=pathlib.Path.cwd();prep=json.loads(pathlib.Path('work/config-study-preflight/lfm-mixture-preparation.json').read_text());base=pathlib.Path(prep['base']);plan=json.loads(pathlib.Path(prep['plan']).read_text());admitted=[]
def save_state(**v):write(base/'preparation-status.json',v)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def launch_queue(planpath,initial,out,log):
 cmd=[sys.executable,'scripts/run_mac_config_queue.py','--plan',str(planpath),'--initial-run',str(initial),'--out',str(out)]
 with pathlib.Path(log).open('xb') as f:q=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
 write(pathlib.Path('work/config-study-preflight/active-queue-plan.json'),{'plan':str(planpath),'initial':str(initial),'out':str(out),'log':str(log),'pid':q.pid,'command':cmd,'operator_paused':False})
 return q
for i,recipe in enumerate(plan['recipes']):
 save_state(stage='admission',config=recipe['id'],admitted=[x['id'] for x in admitted])
 existing=json.loads(pathlib.Path(recipe['config']).read_text())
 if existing.get('speculation_admission'):
  recipe.pop('requires_spec_admission');recipe['config_sha256']=sha(recipe['config']);admitted.append(recipe);continue
 if recipe['requires_spec_admission']:
  if json.loads(pathlib.Path('work/config-study-preflight/active-spec-admission.json').read_text())['config']==recipe['config']:
   r=json.loads(pathlib.Path('work/config-study-preflight/active-spec-admission.json').read_text());out=pathlib.Path(r['out'])
   while True:
    p=out/'check.json';x=json.loads(p.read_text()) if p.exists() else {}
    try:os.kill(r['pid'],0);alive=True
    except ProcessLookupError:alive=False
    if not alive:break
    time.sleep(1)
  else:
   out=pathlib.Path('results/config-study-20261120/m4b/admissions')/(base.name+'-'+recipe['id'])
   cmd=[sys.executable,'work/config-study-preflight/check_speculation_model.py','--config',recipe['config'],'--out',str(out)]
   out.parent.mkdir(parents=True,exist_ok=True)
   if not (out/'check.json').exists():
    with out.with_suffix('.log').open('xb') as f:
     q=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);write(pathlib.Path('work/config-study-preflight/active-spec-admission.json'),{'config':recipe['config'],'out':str(out),'log':str(out.with_suffix('.log')),'pid':q.pid,'command':cmd});q.wait()
  x=json.loads((out/'check.json').read_text())
  if not x.get('all_equal'):
   save_state(stage='admission_rejected',config=recipe['id'],evidence=str(out));continue
  p=pathlib.Path(recipe['config']);c=json.loads(p.read_text());c['speculation_admission']={'path':str(out/'check.json'),'sha256':sha(out/'check.json'),'lock_path':str(out/'ngram-simple/lock.json'),'lock_sha256':sha(out/'ngram-simple/lock.json')};write(p,c)
 recipe.pop('requires_spec_admission');recipe['config_sha256']=sha(recipe['config']);admitted.append(recipe)
plan['recipes']=admitted;write(base/'plan.json',plan)
initial={'already_complete':True,'directory':'work/config-study-queues/20261120-122316-with-speculation/execution/02-lfm25-S2-ctx8K-single/evaluation','config_label':'lfm25-S2-ctx8K-single','export_name':'lfm25-S2-ctx8K-single-execution'};write(base/'initial.json',initial)
if pathlib.Path('work/config-study/PAUSE').exists():sys.exit(3)
execbase=pathlib.Path('work/config-study-queues')/(base.name+'-'+str(int(time.time())))
execbase.mkdir(parents=True,exist_ok=True)

save_state(stage='lfm_queue',admitted=[x['id'] for x in admitted]);q=launch_queue(base/'plan.json',base/'initial.json',execbase/'execution',execbase/'queue-driver.log');rc=q.wait()
if rc or pathlib.Path('work/config-study/PAUSE').exists():save_state(stage='stopped',returncode=rc);sys.exit(rc or 3)
# New charging protocol cannot be appended to the frozen full-battery Qwen lock.
r=json.loads(pathlib.Path('work/config-study-preflight/operator-pause-resume.json').read_text());qp=json.loads(pathlib.Path(r['remaining_plan']).read_text())
for recipe in qp['recipes']:
 original=json.loads(pathlib.Path(recipe['config']).read_text());original['power_protocol']='ac_charging_allowed';original['power_protocol_authorization']='2026-11-20 operator: run while charging';original['config_id']+='-charging'
 p=base/('charging-'+pathlib.Path(recipe['config']).name);write(p,original);recipe['config']=str(p);recipe['config_sha256']=sha(p)
write(base/'qwen-charging-plan.json',qp)
last=admitted[-1]['id'];directory=execbase/'execution'/f'{len(admitted):02d}-{last}'/'evaluation'
write(base/'qwen-initial.json',{'directory':str(directory),'already_complete':True,'config_label':last,'export_name':last+'-execution'})
supervisor=launch_queue(base/'qwen-charging-plan.json',base/'qwen-initial.json',execbase/'qwen-execution',execbase/'qwen-queue-driver.log');rc=supervisor.wait();save_state(stage='finished' if rc==0 else 'stopped',returncode=rc)
