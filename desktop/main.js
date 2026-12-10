const {app,BrowserWindow,dialog}=require('electron');
const {spawn}=require('node:child_process');const path=require('node:path');const net=require('node:net');
let backend, win, output='', closing=false;
// Python for the backend: BNQA_PYTHON, else the conda environment BNQA_CONDA_ENV (default "bnqa")
// found via the active environment or the usual conda install folders, else python on PATH.
function findPython(){
  if(process.env.BNQA_PYTHON)return process.env.BNQA_PYTHON;
  const fs=require('node:fs'),os=require('node:os'),win32=process.platform==='win32',home=os.homedir();
  const name=process.env.BNQA_CONDA_ENV||'bnqa';
  const exe=prefix=>win32?path.join(prefix,'python.exe'):path.join(prefix,'bin','python');
  const candidates=[];
  if(process.env.CONDA_PREFIX&&path.basename(process.env.CONDA_PREFIX)===name)candidates.push(exe(process.env.CONDA_PREFIX));
  const roots=[process.env.CONDA_EXE&&path.resolve(path.dirname(process.env.CONDA_EXE),'..'),
    ...['miniforge3','miniconda3','anaconda3','mambaforge'].map(r=>path.join(home,r)),
    path.join(home,'.conda'),
    ...(win32?[process.env.LOCALAPPDATA&&path.join(process.env.LOCALAPPDATA,'miniforge3'),'C:\\ProgramData\\miniforge3','C:\\ProgramData\\miniconda3','C:\\ProgramData\\anaconda3']
            :['/opt/conda','/opt/miniforge3','/opt/miniconda3','/opt/homebrew/Caskroom/miniforge/base'])].filter(Boolean);
  for(const r of roots)candidates.push(exe(path.join(r,'envs',name)));
  for(const c of candidates){try{if(fs.existsSync(c))return c;}catch{}}
  return win32?'python':'python3';
}
async function freePort(){return new Promise((resolve,reject)=>{const s=net.createServer();s.on('error',reject);s.listen(0,'127.0.0.1',()=>{const p=s.address().port;s.close(()=>resolve(p));});});}
app.whenReady().then(async()=>{
  try{
    let url=process.env.BNQA_URL;
    if(url){const u=new URL(url);if(u.protocol!=='http:'||!['127.0.0.1','localhost'].includes(u.hostname))throw new Error('BNQA_URL must be a loopback URL. Use an SSH tunnel for remote GPUs.');}
    else{
      const port=await freePort();url=`http://127.0.0.1:${port}`;
      const root=app.isPackaged?path.join(process.resourcesPath,'backend'):path.resolve(__dirname,'..');
      const python=findPython();output+=`Python: ${python}\n`;
      const args=['-u','-m','bnqa.cli','serve','--port',String(port)];if(process.env.BNQA_DEMO==='1')args.push('--demo');
      backend=spawn(python,args,{cwd:root,env:{...process.env,BNQA_HOME:process.env.BNQA_HOME||path.join(app.getPath('userData'),'workspace')},stdio:['ignore','pipe','pipe']});
      backend.stdout.on('data',b=>output=(output+b.toString()).slice(-4000));backend.stderr.on('data',b=>output=(output+b.toString()).slice(-4000));
      backend.on('error',e=>{output+=e.message;});
      backend.on('exit',code=>{if(!closing&&win&&!win.isDestroyed())dialog.showErrorBox('QA Lab backend stopped',`The Python backend exited (code ${code}).\n\n`+output.slice(-1500));});
    }
    let ready=false;
    for(let i=0;i<100;i++){try{const r=await fetch(url+'/api/state');if(r.ok){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,100));}
    if(!ready)throw new Error('Backend did not start. Create the conda environment (scripts/conda_setup), or set BNQA_CONDA_ENV to its name or BNQA_PYTHON to its python.\n'+output);
    win=new BrowserWindow({width:1400,height:960,minWidth:760,minHeight:620,webPreferences:{nodeIntegration:false,contextIsolation:true,sandbox:true}});
    win.webContents.setWindowOpenHandler(()=>({action:'deny'}));
    win.webContents.on('will-navigate',(e,target)=>{if(new URL(target).origin!==new URL(url).origin)e.preventDefault();});
    win.on('close',async e=>{
      if(closing||!backend)return;
      e.preventDefault();
      try{const state=await (await fetch(url+'/api/state')).json();
        if(state.active){dialog.showMessageBoxSync(win,{type:'info',message:'A job is running. Keep this window open until it finishes.',buttons:['Keep open']});return;}
      }catch{}
      closing=true;win.close();
    });
    await win.loadURL(url);
    // Smoke test: `npm run smoke` (or BNQA_SCREENSHOT=file.png) loads the UI, saves a screenshot and exits.
    const shot=process.env.BNQA_SCREENSHOT||(process.argv.includes('--smoke')?path.join(app.getPath('temp'),'bnqa-smoke.png'):null);
    if(shot){
      await win.webContents.executeJavaScript("new Promise(r=>{const t=setInterval(()=>{if(document.querySelector('#status').textContent.includes('ready')||document.querySelector('#status').textContent.includes('Demo')){clearInterval(t);r();}},100);})");
      const img=await win.webContents.capturePage();require('node:fs').writeFileSync(shot,img.toPNG());
      console.log('SMOKE_OK '+shot+' '+(await win.webContents.executeJavaScript("document.querySelector('#status').textContent")));
      closing=true;app.quit();
    }
  }catch(e){dialog.showErrorBox('QA Lab could not start',e.message);app.quit();}
});
app.on('window-all-closed',()=>app.quit());
app.on('will-quit',()=>{if(backend)backend.kill();});
