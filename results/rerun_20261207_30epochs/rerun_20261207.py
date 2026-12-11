import os,sys,json,time,hashlib,subprocess,traceback
from pathlib import Path
ROOT=Path('/Users/christophe/Documents/Columbia Classes/nba-rl-staking')
OUT=ROOT/'results'/'rerun_20261207_30epochs'
os.environ.update(STAKING_RESULTS=str(OUT),STAKING_DATA=str(ROOT/'data'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/tmp/staking-rerun-mpl',IPYTHONDIR='/tmp/staking-rerun-ipython',JUPYTER_RUNTIME_DIR='/tmp/staking-rerun-jupyter')
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'];os.environ['PYTHONPATH']=str(ROOT/'src');sys.path.insert(0,str(ROOT/'src'));os.chdir(ROOT)
import nbformat
from nbclient import NotebookClient
from staking import config,experiments as e
OUT.mkdir(parents=True,exist_ok=True)
assert not list((OUT/'runs').rglob('result.json')),'Refusing to reuse completed training; choose a fresh output directory'
status={'stage':'setup','complete':False,'started_at':time.time(),'epochs':config.EPOCHS,'workers':2,'start_method':'spawn','final_test_evaluated':False}
def save():
 p=OUT/'status.tmp';p.write_text(json.dumps(status,indent=2)+'\n');p.replace(OUT/'status.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src').rglob('*.py')}
manifest={'source_sha256':source,'data_sha256':{str(p):sha(p) for p in [config.GAMES_CSV,config.CONTEXT_CSV]},'notebook_sha256':sha(ROOT/'notebooks/03_experiments.ipynb'),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'epochs':config.EPOCHS,'gamma':.99,'reward_scale':100.,'seed_policy':'Same configured seeds; fresh training, no previous result reuse.','execution_adjustments':'Two spawn workers avoid macOS fork crash; separate STAKING_RESULTS; QUICK=False.'}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');save()
try:
 t=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider'],capture_output=True,text=True);(OUT/'tests.log').write_text(t.stdout+t.stderr);print(t.stdout+t.stderr,flush=True);t.check_returncode()
 nb=nbformat.read(ROOT/'notebooks/03_experiments.ipynb',as_version=4)
 for c in nb.cells:
  if c.cell_type=='code':
   c.outputs=[];c.execution_count=None
   if '# Parameters' in c.source:
    import re
    c.source=re.sub(r'(?m)^WORKERS = \d+', 'WORKERS = 2',c.source)
    c.source=re.sub(r'(?m)^QUICK = (True|False)', 'QUICK = False',c.source)
    c.source=c.source.replace('from staking import config, experiments, policies, io','from staking import config, experiments, policies, io\n# Execution-only fix: prefer spawn over fork on macOS.\nexperiments.multiprocessing.get_all_start_methods = lambda: ["spawn"]')
 nb.cells[0].source="import os\nos.environ['STAKING_RESULTS'] = "+repr(str(OUT))+"\nos.environ['STAKING_DATA'] = "+repr(str(ROOT/'data'))+'\n'+nb.cells[0].source
 path=OUT/'03_experiments.executed.ipynb';client=NotebookClient(nb,timeout=None,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
 status['stage']='notebook';save()
 try:
  with client.setup_kernel():
   for i,c in enumerate(nb.cells):
    if c.cell_type!='code':continue
    status['cell']=i;save();start=time.time();print('CELL',i,'START',flush=True)
    client.execute_cell(c,i);nbformat.write(nb,path)
    for o in c.get('outputs',[]):
     if o.output_type=='stream':print(o.text[-5000:],flush=True)
    print('CELL',i,'DONE',round(time.time()-start,2),'seconds',flush=True)
 finally:nbformat.write(nb,path)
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
except BaseException:
 status.update(stage='failed',error=traceback.format_exc());save();raise
