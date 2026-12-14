import os,sys,json,time,hashlib,subprocess,traceback,shutil
from pathlib import Path
ROOT=Path('/Users/christophe/Documents/Columbia Classes/nba-rl-staking')
RERUN=ROOT/'results/rerun_20261207_30epochs'
AUDIT=ROOT/'results/05_ablation'
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/staking-dec14-mpl',IPYTHONDIR='/tmp/staking-dec14-ipython',JUPYTER_RUNTIME_DIR='/tmp/staking-dec14-jupyter',STAKING_RESULTS=str(ROOT/'results'),STAKING_DATA=str(ROOT/'data'))
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'];os.environ['PYTHONPATH']=str(ROOT/'src');sys.path.insert(0,str(ROOT/'src'));os.chdir(ROOT)
import nbformat
from nbclient import NotebookClient
AUDIT.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src').rglob('*.py')}
manifest={'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_sha256':source,'started_at':time.time(),'final_test_authorization':'User forwarded explicit instructions on December 14, 2026: run once after checks, regardless of ablation outcome.','planned_final_agents':'Original v2 beta=1, seeds 0-9, full and per_game; no seed selection from ablations.'}
(AUDIT/'execution_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
status={'stage':'setup','complete':False,'final_test_run':False,'started_at':time.time()}
def save():
 p=AUDIT/'run_status.tmp';p.write_text(json.dumps(status,indent=2)+'\n');p.replace(AUDIT/'run_status.json')
def codecell(s):return nbformat.v4.new_code_cell(s)
# Stop after the first six v2 cases if they fail to reproduce the overnight checkpoints.
GATE='''
# Execution gate requested by the group: compare all six v2 runs before other variants.
if v == "v2" and seed == SEEDS[-1] and s == SETTINGS[-1][0]:
    checks = []
    for case in results:
        if case["variant"] != "v2":
            continue
        spec_ref = ex.make_spec(case["setting"], case["beta"], case["seed"], sigma=case["sigma"])
        path_ref = RERUN_RUNS / ex.spec_name(spec_ref) / "result.json"
        assert path_ref.exists(), f"Missing overnight result: {path_ref}"
        ref = io.load_json(path_ref)
        fields = ["eval_log_growth", "eval_max_drawdown", "eval_reward", "eval_bets"]
        matching = all(math.isclose(case[k], ref[k], rel_tol=1e-9, abs_tol=1e-9) for k in fields)
        same_epoch = case["selected_epoch"] == ref["selected_epoch"]
        checks.append(dict(run=ex.spec_name(spec_ref), same_eval_numbers=matching, same_epoch=same_epoch))
    io.save_json(checks, OUT / "v2_reproduction.json")
    assert len(checks) == 6 and all(c["same_eval_numbers"] and c["same_epoch"] for c in checks), "V2 reproduction mismatch: STOP and notify the user."
    print("V2 REPRODUCTION GATE PASSED: all six runs match evaluation numbers and selected epoch.", flush=True)
'''
def execute(name,prepare,output):
 nb=nbformat.read(ROOT/'notebooks'/name,as_version=4);prepare(nb)
 for c in nb.cells:
  if c.cell_type=='code':c.outputs=[];c.execution_count=None
 client=NotebookClient(nb,timeout=None,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
 try:
  with client.setup_kernel():
   for i,c in enumerate(nb.cells):
    if c.cell_type!='code':continue
    status['notebook']=name;status['cell']=i;save();print('CELL',name,i,'START',flush=True);t=time.time()
    client.execute_cell(c,i);nbformat.write(nb,output)
    for o in c.get('outputs',[]):
     if o.output_type=='stream':print(o.text[-12000:],flush=True)
    print('CELL',i,'DONE',round(time.time()-t,2),'seconds',flush=True)
 finally:nbformat.write(nb,output)
 return nb
def prep05(nb):
 nb.cells[0].source="import os\nos.environ['STAKING_RESULTS'] = "+repr(str(ROOT/'results'))+'\n'+nb.cells[0].source
 for c in nb.cells:
  if c.cell_type=='code' and c.source.startswith('# Running all'):
   c.source=c.source.replace('# Running all 30','# Running all configured ablation variants (42 runs)')
   # Insert gate after append; job tuple is (s,b,sig,seed,v).
   c.source=c.source.replace('    results.append(r)','    results.append(r)\n    s, b, sig, seed, v = job\n'+''.join('    '+line+'\n' for line in GATE.strip().splitlines()))
def prep04(nb,final):
 nb.cells[0].source="import os\nos.environ['STAKING_RESULTS'] = "+repr(str(RERUN))+'\n'+nb.cells[0].source
 nb.cells[1].source='# Parameters\nQUICK = False\nHEADLINE_BETA = 1.0\nRUN_FINAL_TEST = '+str(final)+'\n'
try:
 save();t=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider'],capture_output=True,text=True);(AUDIT/'tests.log').write_text(t.stdout+t.stderr);print(t.stdout+t.stderr,flush=True);t.check_returncode()
 status['stage']='ablation';save();execute('05_ablation.ipynb',prep05,ROOT/'notebooks/05_ablation.ipynb')
 checks=json.loads((AUDIT/'v2_reproduction.json').read_text());assert all(c['same_eval_numbers'] and c['same_epoch'] for c in checks)
 status['stage']='ablation_verification';save()
 runs=json.loads('[]')
 for p in (AUDIT/'runs').glob('*/result.json'):
  r=json.loads(p.read_text());h=json.loads((p.parent/'history.json').read_text());assert len(h)==r['epochs'];assert r['selected_epoch']==max(h,key=lambda v:v['select_reward'])['epoch'];assert all(0<=v['policy_entropy']<=__import__('math').log(7)+1e-9 and 0<=v['skip_share']<=1 for v in h);runs.append(r)
 assert len(runs)==42,len(runs)
 (AUDIT/'verification.json').write_text(json.dumps({'runs':42,'all_history_checks_passed':True,'v2_reproduction_cases':6,'v2_reproduction_passed':True,'entropy_definition':'Empirical entropy of greedy action frequencies across selection decisions, not conditional stochastic policy entropy.','scope':'Finite tested ablations cannot prove that a remaining gap is intrinsic to the task.'},indent=2)+'\n')
 status['stage']='notebook04_preflight';save();execute('04_final_and_figures.ipynb',lambda n:prep04(n,False),AUDIT/'04_preflight.executed.ipynb')
 finalpath=RERUN/'04_final/final_test.csv';assert not finalpath.exists(),'Final test already exists: refusing to rerun.'
 # Freeze/check every original headline checkpoint before any final results are evaluated.
 frozen={}
 for obs in ['full','per_game']:
  for seed in range(10):
   d=RERUN/'runs/v2'/f'real_b1_{obs}_seed{seed}';assert (d/'selected.pt').exists();frozen[str(d.relative_to(ROOT))]={'selected_sha256':sha(d/'selected.pt'),'result_sha256':sha(d/'result.json')}
 for n,h in source.items():assert sha(ROOT/n)==h,n
 (AUDIT/'frozen_final_agents.json').write_text(json.dumps(frozen,indent=2)+'\n')
 marker=RERUN/'04_final/final_test_started_once.json';marker.parent.mkdir(parents=True,exist_ok=True)
 with marker.open('x') as f:json.dump({'started_at':time.time(),'agents':20,'authorization':'Explicit user instruction, December 14, 2026'},f,indent=2)
 status['stage']='final_test_once';save();execute('04_final_and_figures.ipynb',lambda n:prep04(n,True),ROOT/'notebooks/04_final_and_figures.ipynb');status['final_test_run']=True;save()
 import pandas as pd,math
 table=pd.read_csv(finalpath);assert len(table)==29 and sum(table.kind=='agent')==20
 assert table.label.nunique()==29
 for _,r in table.iterrows():assert math.isclose(r.log_growth,math.log(r.final_bankroll/1000),abs_tol=1e-9)
 for d,hashes in frozen.items():assert sha(ROOT/d/'selected.pt')==hashes['selected_sha256']
 for n,h in source.items():assert sha(ROOT/n)==h,n
 (AUDIT/'final_test_verification.json').write_text(json.dumps({'all_checks_passed':True,'rows':29,'frozen_agents':20,'baselines':9,'no_retraining':True,'original_v2_agents_used':True,'source_unchanged':True,'final_test_csv_sha256':sha(finalpath)},indent=2)+'\n')
 status.update(stage='complete',complete=True,finished_at=time.time());save();print('ABLATION_AND_ONE_TIME_FINAL_TEST_COMPLETE',flush=True)
except BaseException:
 status.update(stage='failed',error=traceback.format_exc());save();print(status['error'],flush=True);raise
