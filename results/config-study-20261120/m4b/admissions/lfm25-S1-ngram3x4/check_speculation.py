import pathlib,sys,json,time,hashlib,copy
sys.path.insert(0,str(pathlib.Path.cwd()))
from harness.config_study.backend import ConfigServer
from harness.config_study.records import ROOT,lock_inputs,write_json,selected_tasks,template_kwargs
from harness.config_study.execution import Worker,absolute_deadline
from harness.config_study.runner import reset_measurement_brightness
from benchmarks.edge_bfcl_250.dataset import prompt_for_turn
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
c=json.loads((ROOT/'configs/config-study/m4b-lfm25-s1-ngram-single-dev.json').read_text());data={};w=None;s=None;result={'purpose':'Development-only speculative mechanism/equivalence check; no evaluation task scores','state':'checking','runs':{}}
try:
 reset_measurement_brightness()
 w=Worker(str(ROOT/'.venv-bfcl/bin/python'),out/'worker.log',ROOT)
 for mode in ['none','ngram-simple']:
  cfg=copy.deepcopy(c);cfg['runtime']['speculation']=mode
  if mode=='none':cfg['runtime'].pop('speculation_parameters',None)
  d=out/mode;d.mkdir();lock=lock_inputs(cfg,'dev',['edge1-dst-003','edge1-dst-008']);write_json(d/'lock.json',lock);s=ConfigServer(cfg,lock,d);s.start();e=s.evidence();write_json(d/'effective_settings.json',e)
  if not e['all_verified']:
   result.update(state='unsupported',detail=e['checks']);write_json(out/'check.json',result);raise RuntimeError('Speculative runtime activation failed')
  cases={}
  for r,_ in selected_tasks('dev',['edge1-dst-003','edge1-dst-008'],'single_turn')['dev_single_turn_20']:
   p=prompt_for_turn(r,0);offered=w.call(op='tools',functions=p['functions']);s.reset_cache()
   with absolute_deadline(100):res=s.chat(p['messages'],offered['tools'],template_kwargs(cfg['runtime']),timeout=100)
   normal={'content':res['content'],'reasoning':res['reasoning'],'calls':[{'name':x['name'],'arguments':x['arguments']} for x in res['server_calls']]}
   cases[r['task_id']]={'normalized_output':normal,'usage':res['usage'],'timings':res['timings'],'speculation':res.get('speculation')};write_json(d/(r['task_id']+'.json'),cases[r['task_id']])
  result['runs'][mode]=cases;write_json(out/'check.json',result);s.stop();s=None
 checks={k:result['runs']['none'][k]['normalized_output']==result['runs']['ngram-simple'][k]['normalized_output'] for k in result['runs']['none']}
 result.update(state='complete',decoded_output_equal=checks,all_equal=all(checks.values()));write_json(out/'check.json',result)
finally:
 if s:s.stop()
 if w:w.close()
