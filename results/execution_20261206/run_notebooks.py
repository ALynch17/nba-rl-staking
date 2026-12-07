import os,sys,json,time,hashlib,shutil,subprocess,traceback
from pathlib import Path
ROOT=Path('/Users/christophe/Documents/Columbia Classes/nba-rl-staking')
OLD=Path('/Users/christophe/Documents/ChatGPT/Reinforcement Learning Final Project')
STAMP='20261206'
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
os.environ['PYTHONPATH']=str(ROOT/'src')
os.environ['MPLCONFIGDIR']='/tmp/nba-staking-matplotlib'
os.environ['IPYTHONDIR']='/tmp/nba-staking-ipython'
os.environ['JUPYTER_RUNTIME_DIR']='/tmp/nba-staking-jupyter'
os.chdir(ROOT)
import nbformat
from nbclient import NotebookClient
AUDIT=ROOT/'results'/'execution_20261206';AUDIT.mkdir(parents=True,exist_ok=True)
status={'started_at':time.time(),'stage':'setup','complete':False,'final_test_run':False,'stages':[]}
def save():
 tmp=AUDIT/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(AUDIT/'status.json')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'src').rglob('*.py')}
(AUDIT/'source_hashes.json').write_text(json.dumps(source,indent=2)+'\n')
for p in (ROOT/'notebooks').glob('*.ipynb'):
 target=AUDIT/(p.stem+'.original.ipynb')
 if not target.exists():shutil.copy2(p,target)
# Reuse only cached raw source files. Notebook 01 performs its own pinned-source checks and rebuild.
for d in ['espn_archive','historical_odds']:
 dst=ROOT/'data'/'raw'/d;dst.mkdir(parents=True,exist_ok=True)
 for p in (OLD/'data'/'raw'/d).iterdir():
  if p.is_file() and not (dst/p.name).exists():shutil.copy2(p,dst/p.name)
def tests(name):
 status['stage']=name;save();r=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider'],capture_output=True,text=True)
 (AUDIT/(name+'.log')).write_text(r.stdout+r.stderr);print(r.stdout+r.stderr,flush=True);r.check_returncode()
def execute(name,quick=None,output=None):
 p=ROOT/'notebooks'/name;n=nbformat.read(p,as_version=4)
 for c in n.cells:
  if c.cell_type=='code' and quick is not None:
   c.source=c.source.replace('WORKERS = 2', 'WORKERS = 1')
   c.source=c.source.replace('QUICK = True','QUICK = '+str(quick)).replace('QUICK = False','QUICK = '+str(quick))
  if c.cell_type=='code' and 'RUN_FINAL_TEST = True' in c.source:raise RuntimeError('Final-test flag must stay False')
 dest=output or p
 for c in n.cells:
  if c.cell_type=='code':c.outputs=[];c.execution_count=None
 start=time.time();status['stage']=name+(' quick' if quick else ' full' if quick is not None else '');save();print('START',status['stage'],flush=True)
 client=NotebookClient(n,timeout=None,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
 try:
  with client.setup_kernel():
   for idx,c in enumerate(n.cells):
    if c.cell_type!='code':continue
    status['cell']=idx;save();t=time.time();print('CELL',name,idx,'START',flush=True)
    client.execute_cell(c,idx)
    nbformat.write(n,dest)
    for out in c.get('outputs',[]):
     if out.output_type=='stream':print(out.text[-2500:],flush=True)
    print('CELL',idx,'DONE seconds',round(time.time()-t,2),flush=True)
 finally:nbformat.write(n,dest)
 elapsed=time.time()-start;status['stages'].append({'notebook':name,'quick':quick,'seconds':elapsed,'output':str(dest)});save();print('DONE',name,quick,round(elapsed,1),flush=True)
def verify_runs(quick):
 sys.path.insert(0,str(ROOT/'src'))
 from staking import experiments as e,config
 seeds=(0,1) if quick else config.SEEDS;head=(0,1,2) if quick else config.HEADLINE_SEEDS
 specs=e.frontier_specs(seeds=seeds)+e.frontier_specs(betas=(1.,),seeds=head)+e.noise_specs(seeds=seeds)+e.ablation_specs(1.,.2,.5,seeds=head)
 names={e.spec_name(s) for s in specs};r=ROOT/'results'/'runs';r=r/'quick' if quick else r
 for name in names:
  p=r/name/'result.json';assert p.exists(),p
  x=json.loads(p.read_text());assert not x.get('failed') and x['epochs']==(2 if quick else 10),name
 print('VERIFIED',len(names),'quick' if quick else 'full','runs',flush=True)
try:
 tests('tests_before_data')
 execute('01_data.ipynb')
 tests('tests_after_data')
 execute('03_experiments.ipynb',True,AUDIT/'03_quick.executed.ipynb');verify_runs(True)
 execute('03_experiments.ipynb',False);verify_runs(False)
 execute('04_final_and_figures.ipynb',False)
 assert not (ROOT/'results'/'04_final'/'final_test.csv').exists(),'Unexpected final-test artifact'
 for name,h in source.items():assert digest(ROOT/name)==h,name
 status.update(stage='complete',complete=True,finished_at=time.time());save();print('ALL_NOTEBOOKS_COMPLETE_FINAL_TEST_DISABLED',flush=True)
except BaseException:
 status['error']=traceback.format_exc();status['stage']='failed';save();print(status['error'],flush=True);raise
