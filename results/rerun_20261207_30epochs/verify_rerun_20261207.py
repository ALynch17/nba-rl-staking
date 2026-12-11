import os,sys,json,hashlib,time,math
from pathlib import Path
ROOT=Path('/Users/christophe/Documents/Columbia Classes/nba-rl-staking')
OUT=ROOT/'results/rerun_20261207_30epochs'
os.environ.update(STAKING_RESULTS=str(OUT),STAKING_DATA=str(ROOT/'data'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(ROOT/'src'))
from staking import config,experiments as e
source=json.loads((OUT/'manifest.json').read_text())['source_sha256']
status=json.loads((OUT/'status.json').read_text())
status.pop('error',None)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():
 p=OUT/'status.tmp';p.write_text(json.dumps(status,indent=2)+'\n');p.replace(OUT/'status.json')
status['stage']='verification';save()
specs=e.frontier_specs()+e.frontier_specs(betas=(1.,),seeds=config.HEADLINE_SEEDS)+e.noise_specs()+e.ablation_specs(1.,.2,.5)
specs={e.spec_name(s):s for s in specs};assert len(specs)==95
import torch,math,pandas as pd
torch.set_num_threads(1);seasons,ctx=e.load_real();assert config.FINAL_SEASON not in seasons
verified=[]
for i,(name,spec) in enumerate(specs.items(),1):
 p=e.RUNS_DIR/name;r=json.loads((p/'result.json').read_text());h=json.loads((p/'history.json').read_text())
 assert r['epochs']==config.EPOCHS and len(h)==config.EPOCHS
 assert r['selected_epoch']==max(h,key=lambda v:v['select_reward'])['epoch']
 if spec['setting']=='real':
  env=e.make_env(seasons[config.EVAL_SEASON],ctx,beta=spec['beta'],obs_set=spec['obs_set'],record=True)
  expected={k:r['eval_'+k] for k in ['log_growth','max_drawdown','final_bankroll','bets','floor_hit']}
 else:
  draws=r['eval_draws'];assert len(draws)==20
  for k in ['log_growth','max_drawdown','floor_hit']:assert math.isclose(sum(d[k] for d in draws)/20,r['eval_'+k],abs_tol=1e-9)
  env=e.synthetic_env(seasons[config.EVAL_SEASON],spec['sigma'],e.eval_draw_seeds()[0],beta=spec['beta'],obs_set=spec['obs_set'],record=True)
  expected={k:draws[0][k] for k in ['log_growth','max_drawdown','floor_hit']}
 a=e.load_agent(p,env.observation_size,env.n_actions);m=e.play(env,a)
 for k,v in expected.items():assert math.isclose(m[k],v,abs_tol=1e-8,rel_tol=1e-8),(name,k)
 assert math.isclose(sum(t['net_profit'] for t in env.trades),m['final_bankroll']-1000,abs_tol=1e-6)
 verified.append(name)
 if i%10==0:print('VERIFIED',i,'/95',flush=True)
for n,count in {'exp1_runs':30,'exp2_runs':40,'exp3_runs':40,'exp1_summary':5,'exp2_summary':8,'exp3_summary':2,'bootstrap_samples':6500}.items():assert len(pd.read_csv(OUT/'03_experiments'/(n+'.csv')))==count,n
for n,h in source.items():assert sha(ROOT/n)==h,n
assert not list(OUT.rglob('final_test.csv'))
(OUT/'verification.json').write_text(json.dumps({'all_checks_passed':True,'runs':95,'epochs_each':config.EPOCHS,'history_epochs_checked':95*config.EPOCHS,'checkpoint_replays':len(verified),'synthetic_replay_scope':'First evaluation draw replayed; all 20 recorded draws checked against aggregate metrics.','final_test_evaluated':False,'sources_unchanged':True},indent=2)+'\n')
status.update(stage='complete',complete=True,finished_at=time.time());save();print('RERUN_COMPLETE_AND_VERIFIED',flush=True)