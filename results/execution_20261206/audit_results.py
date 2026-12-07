import os,sys,json,math,hashlib,time
from pathlib import Path
ROOT=Path('/Users/christophe/Documents/Columbia Classes/nba-rl-staking')
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(ROOT/'src'))
import torch
import pandas as pd
from staking import config,experiments as e
from staking.agent import DoubleDQN
torch.set_num_threads(1)
r=ROOT/'results'/'runs';out=ROOT/'results'/'execution_20261206'
for name,h in json.loads((out/'source_hashes.json').read_text()).items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
specs=e.frontier_specs()+e.frontier_specs(betas=(1.,),seeds=config.HEADLINE_SEEDS)+e.noise_specs()+e.ablation_specs(1.,.2,.5)
specs={e.spec_name(s):s for s in specs};assert len(specs)==95
seasons,context=e.load_real();assert config.FINAL_SEASON not in seasons
verified=[]
for i,(name,spec) in enumerate(specs.items(),1):
 p=r/name;x=json.loads((p/'result.json').read_text());hist=json.loads((p/'history.json').read_text())
 assert x['epochs']==10 and len(hist)==10 and not x.get('failed'),name
 assert x['selected_epoch']==max(hist,key=lambda h:h['select_reward'])['epoch'],name
 if spec['setting']=='real':
  env=e.make_env(seasons[config.EVAL_SEASON],context,beta=spec['beta'],obs_set=spec['obs_set'],record=True)
  expected={k:x['eval_'+k] for k in ['log_growth','max_drawdown','floor_hit','final_bankroll','bets']}
 else:
  env=e.synthetic_env(seasons[config.EVAL_SEASON],spec['sigma'],e.eval_draw_seeds()[0],beta=spec['beta'],obs_set=spec['obs_set'],record=True)
  draws=x['eval_draws'];assert len(draws)==20 and [d['seed'] for d in draws]==e.eval_draw_seeds()
  for key in ['log_growth','max_drawdown','floor_hit']:assert math.isclose(sum(d[key] for d in draws)/20,x['eval_'+key],abs_tol=1e-9)
  expected={k:draws[0][k] for k in ['log_growth','max_drawdown','floor_hit']}
 agent=e.load_agent(p,env.observation_size,env.n_actions)
 m=e.play(env,agent)
 for key,v in expected.items():assert math.isclose(m[key],v,rel_tol=1e-8,abs_tol=1e-8),(name,key,m[key],v)
 assert math.isclose(sum(t['net_profit'] for t in env.trades),m['final_bankroll']-config.INITIAL_BANKROLL,abs_tol=1e-6),name
 trace=pd.read_csv(p/'trace.csv');assert len(trace)==m['decisions'],name
 assert all(t['fraction']<=.05+1e-9 for t in env.trades),name
 verified.append({'run':name,'setting':spec['setting'],'replayed':True,'bets':m['bets']})
 if i%10==0:print('Audited',i,'/95',flush=True)
counts={'exp1_runs':30,'exp1_summary':5,'exp2_runs':40,'exp2_summary':8,'exp3_runs':40,'exp3_summary':2,'bootstrap_samples':6500}
for name,n in counts.items():assert len(pd.read_csv(ROOT/'results'/'03_experiments'/(name+'.csv')))==n,name
for name in ['exp1_learning_curves','exp1_frontier','exp2_advantage_vs_sigma','exp3_lambda_vs_drawdown']:
 for ext in ['png','pdf']:assert (ROOT/'results'/'03_experiments'/(name+'.'+ext)).stat().st_size>1000
assert not (ROOT/'results'/'04_final'/'final_test.csv').exists()
report={'all_checks_passed':True,'full_unique_runs':95,'quick_unique_runs':34,'checkpoint_replays':95,'synthetic_replay_scope':'First of 20 saved evaluation draws per synthetic checkpoint; aggregate metrics checked across all 20 recorded draws.','expected_table_rows':counts,'final_test_evaluated':False,'sources_unchanged':True,'checks':verified}
(out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print('AUDIT PASSED',flush=True)
