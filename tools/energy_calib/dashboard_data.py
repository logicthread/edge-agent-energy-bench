"""Build the JSON datasets behind the team dashboard (claude.ai artifact) from both AC campaign reports.
usage: .venv/bin/python tools/energy_calib/dashboard_data.py <out_dir>"""
import json, os, sys, re, statistics as st, time
ROOT='/Users/clickershit/iiith/pai_proj/edge-agent-energy-bench'
sys.path.insert(0, ROOT+'/tools/energy_calib')
import analyze as A, campaign_report as CR
OUT=sys.argv[1]
CAMPS=[('2026-10-15','2026-10-15_ac_campaign','Night 1 · max brightness'),('2026-10-16','2026-10-16_ac_campaign_bright0','Night 2 · brightness 0')]
MID={'lfm2.5-2.6b-qad-q4_0':'LFM2.5-2.6B','granite-4.0-h-micro-q4_0':'Granite-4.0-H-Micro','qwen3.5-4b-q4_k_m':'Qwen3.5-4B','gemma-4-e2b-it-qat-q4_0':'Gemma 4 E2B'}
num=lambda x: None if x in ('nan','','—') else float(x.rstrip('%'))
def tables(path):
    sec=None; out={}
    for l in open(path):
        if l.startswith('## '): sec=l[3:].strip()
        elif l.startswith('### '): sec=l[4:].strip()
        elif l.startswith('|') and not l.startswith('|---'):
            c=[x.strip() for x in l.strip().strip('|').split('|')]
            out.setdefault(sec,[]).append(c)
    return out
calib=[];bench=[];tsum=[];att=[];soak=[];seen=set()
for cid,folder,label in CAMPS:
    d=os.path.join(ROOT,'results',folder); T=tables(d+'/report.md')
    for c in T['Calibration constants per run'][1:]:
        if c[0].startswith('battery'):
            if c[0] in seen: continue
            seen.add(c[0]); camp='2026-10-15 battery'
        else: camp=cid
        calib.append(dict(campaign=camp,run=c[0],dram_pj_b=num(c[1]),mem_pj_b=num(c[2]),pstr_pj_b=num(c[3]),gpu_pj_flop=num(c[4]),read_gbps=num(c[5]),
            checks_passed=sum(x=='PASS' for x in c[6:10]),c5a=c[10],c5b=c[11]))
    for sec,kind in [('Decode tg256: per run','decode tg256'),('Prefill pp512: per run','prefill pp512'),('Prefill pp2048: per run','prefill pp2048')]:
        for c in T[sec][1:]:
            run=c[0]; cond='hot' if run.startswith('C1') else 'cool'
            proto='cooldown per model' if run.startswith('A3') else ('fixed order' if run.startswith('A1') else ('after 20-min soak' if run=='C1_hot_bench_1' else 'after 10-min soak'))
            bench.append(dict(campaign=cid,kind=kind,run=run,cond=cond,protocol=proto,model=c[1],tok_s=num(c[2]),ms_per_tok=num(c[3]),mj_raw=num(c[4]),mj_cpstr=num(c[5]),
                mj_own_idle=num(c[6]),mj_ioreport=num(c[7]),mj_dram=num(c[8]),dram_share=num(c[9]),gpu_share=num(c[10]),w_pstr=num(c[11]),w_gpu=num(c[12]),tmax_c=num(c[13]),therm=int(c[14])))
    for c in T['Agent tasks: energy per task, energy per success'][1:]:
        k,n=re.match(r'(\d+)/(\d+)',c[3]).groups()
        tsum.append(dict(campaign=cid,model=c[0],cond=c[1],attempts=int(c[2]),successes=int(k),success_rate=int(k)/int(n),mean_j_task=num(c[4]),mean_j_raw=num(c[5]),
            j_per_success=num(c[8]),mean_latency_s=num(c[9]),mj_per_out_tok=num(c[10].replace(' mJ','')),tmax_c=num(c[11])))
    # per-attempt
    tps={}
    for cond,sub in [('cool','A2_cool_tasks'),('hot','C2_hot_tasks')]:
        for l in open(f'{d}/{sub}/attempts.jsonl'):
            a=json.loads(l)
            ds=[s['decode_tps'] for s in a['trace'] if s.get('decode_tps') and s.get('completion_tokens',0)>50]
            tps[(cond,MID[a['model_id']],a['task_id'],str(a['repeat']))]=(st.median(ds) if ds else None,a['t_start_epoch'])
    for c in T['Per attempt'][1:]:
        dt,ep=tps[(c[0],c[1],c[2],c[3])]
        att.append(dict(campaign=cid,cond=c[0],model=c[1],task=c[2],rep=int(c[3]),success=c[5]=='PASS',wall_s=num(c[6]),e_cpstr_j=num(c[7]),e_raw_j=num(c[8]),
            out_tokens=int(c[11]),steps=int(c[12]),tmax_c=num(c[13]),decode_tok_s=round(dt,2) if dt else None,
            start=time.strftime('%Y-%m-%dT%H:%M:%S',time.localtime(ep))))
    # soak
    p_on,p_off,_,_=CR.display_floors(d); P0=(p_on,p_off)
    tp=f'{d}/B_soak/soak1_lfm_tg_energy.txt'; jp=f'{d}/B_soak/soak1_lfm_tg.jsonl'
    ts=[s for s in A.load_json_lines(tp,'TS') if '_epoch' in s and s['_pstr'] is not None]
    t0=None
    for c in (json.loads(l) for l in open(jp)):
        if 'avg_ts' not in c: continue
        t0=t0 or c['t_start_epoch']; lag=2.7
        w=[s for s in ts if c['t_start_epoch']+lag+1<=s['_epoch']<=c['t_end_epoch']+lag]
        if not w: continue
        p=st.mean(s['_pstr']-CR.floor_of(s,P0) for s in w)
        soak.append(dict(campaign=cid,chunk=c['chunk'],minutes=round(((c['t_start_epoch']+c['t_end_epoch'])/2-t0)/60,2),tok_s=round(c['avg_ts'],2),
            w_above_floor=round(p,2),mj_per_tok=round(1e3*p/c['avg_ts'],1),tmax_c=round(max(s.get('_tmax') or 0 for s in w),1),therm=max(s.get('_therm',0) for s in w)))
for n,rows in [('calibration',calib),('bench',bench),('task_summary',tsum),('attempts',att),('soak',soak)]:
    json.dump(rows,open(f'{OUT}/{n}.json','w'),separators=(',',':'))
    print(n,len(rows),os.path.getsize(f'{OUT}/{n}.json'))
