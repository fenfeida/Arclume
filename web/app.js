"use strict";
const el=k=>document.getElementById(k), all=s=>Array.from(document.querySelectorAll(s));
const key=document.querySelector('meta[name=arc]').content;
let latest=null, metric='rate', sending=false, edited=false, chartKey='', messageTimer;
const num=(x,n=0)=>Number.isFinite(x)?x.toFixed(n):'—';
const announce=text=>{el('toast').hidden=false;el('toast').textContent=text;clearTimeout(messageTimer);messageTimer=setTimeout(()=>el('toast').hidden=true,5300)};
const address=p=>'http://127.0.0.1:'+p+'/v1';
const val=k=>Number(el(k).value);
const isDark=()=>document.documentElement.classList.contains('dark');
document.documentElement.classList.toggle('dark',localStorage.arcTheme==='dark'||(!localStorage.arcTheme&&matchMedia('(prefers-color-scheme: dark)').matches));
el('theme').onclick=()=>{document.documentElement.classList.toggle('dark');localStorage.arcTheme=isDark()?'dark':'light'};
el('aurora').innerHTML=Array.from({length:92},(_,i)=>{
 const t=i/92;
 return '<path d="M 0 '+(136+t*34)+' C 280 '+(50+t*166)+' 380 '+(7+t*55)+' 460 '+(54+t*26)+' S 700 '+(167-t*130)+' 860 '+(-110+112*t)+'" fill="none" stroke="#77ffe0" stroke-width="'+(i%9?.7:1.3)+'" opacity="'+(.045+Math.sin(t*Math.PI)*.28)+'"/>'+
 '<path d="M 38 157 Q 420 '+(160-74*t)+' 522 '+(53+t*21)+' T 886 '+(-79+t*166)+'" fill="none" stroke="#74e5ff" opacity=".09"/>';
}).join('');
const names=[['threads','CPU 线程',2,32,1],['temperature','温度',0,2,.05],['top_p','Top P',.05,1,.01],['top_k','Top K',1,100,1],['limit','输出上限',1,8192,1]];
for(const [k,label,min,max,step] of names){
 const attrs=' min="'+min+'" max="'+max+'" step="'+step+'"';
 el(k==='threads'?'cpu':'params').insertAdjacentHTML('beforeend','<label for="'+k+'">'+label+'<input type="number" required id="'+k+'"'+attrs+'><input aria-label="'+label+'滑块" type="range" id="'+k+'Bar"'+attrs+'></label>');
 el(k).oninput=()=>{el(k+'Bar').value=el(k).value};
 el(k+'Bar').oninput=()=>{el(k).value=el(k+'Bar').value};
}
function fill(c){
 el('ctx').value=c.ctx;
 for(const [k]of names)el(k).value=el(k+'Bar').value=c[k];
 edited=false;hint();
}
function hint(){
 const long=val('ctx')>=65536;
 const restart=latest?.loaded&&['ctx','threads'].some(k=>latest.loaded[k]!==val(k));
 el('hint').textContent=restart?'已加载的运行参数不同，停止并重新启动后应用。':long?'长上下文会增加显存占用。输入与输出共用 '+val('ctx')/1024+'K 窗口。':'输入和输出共用上下文窗口。建议为回答预留足够空间。';
 el('save').disabled=!edited;
}
el('tune').oninput=()=>{edited=true;hint()};
el('reset').onclick=()=>{if(latest)fill(latest.config)};
async function post(op,data={}){
 const r=await fetch('/api/'+op,{method:'POST',headers:{'Content-Type':'application/json','X-Arclume':key},body:JSON.stringify(data)});
 if(!r.ok)throw Error((await r.json()).error||'请求失败');
 return r;
}
el('tune').onsubmit=async e=>{
 e.preventDefault();const c={ctx:val('ctx')};
 for(const [k] of names)c[k]=val(k);
 try{await post('save',c);edited=false;await update();announce('参数已保存')}catch(e){announce(e.message)}
};
el('power').onclick=async()=>{
 if(latest.status==='off'&&edited){announce('请先保存参数或还原改动，再启动引擎');return}
 el('power').disabled=true;
 try{await post(latest.status==='off'?'start':'stop')}catch(e){announce(e.message)}
 await update();
};
el('install').onclick=async()=>{
 try{el('install').disabled=true;await post('download')}catch(e){announce(e.message)}
 await update();
};
el('endpoint').onclick=async()=>{
 if(!latest)return;
 try{await navigator.clipboard.writeText(address(latest.port));announce('已复制 API 地址')}catch{announce(address(latest.port))}
};
function draw(rows){
 const svg=el('chart').firstElementChild,w=el('chart').clientWidth,h=el('chart').clientHeight;
 const v=rows.map(x=>x[metric]), valid=v.filter(Number.isFinite);
 const sig=[w,h,metric,...v].join('|');if(sig===chartKey)return;chartKey=sig;
 el('empty').hidden=valid.length>0;
 el('empty').textContent=rows.length?'该指标暂无有效读数':'试跑后将显示逐条请求曲线';
 const max=metric==='accepted'?100:Math.max(4,Math.ceil(Math.max(...valid,0)*1.1/4)*4),left=44;
 const x=i=>left+(w-left-8)*(rows.length===1?.5:i/(rows.length-1));
 const y=n=>h-12-(h-23)*n/max;
 let shape='';
 for(let i=0;i<=4;i++){
  let value=max*i/4,yy=y(value);
  shape+='<path stroke="var(--line)" stroke-dasharray="3 4" d="M '+left+' '+yy+' H '+w+'"/>';
  if(valid.length)shape+='<text x="2" y="'+(yy+4)+'" font-size="11" fill="var(--sub)">'+value+'</text>';
 }
 v.forEach((n,i)=>{
  if(!Number.isFinite(n))return;
  if(Number.isFinite(v[i-1]))shape+='<path d="M '+x(i-1)+' '+y(v[i-1])+' L '+x(i)+' '+y(n)+'" stroke="var(--primary)" stroke-width="2" fill="none"/>';
  shape+='<circle cx="'+x(i)+'" cy="'+y(n)+'" r="3.5" fill="var(--primary)"><title>#'+(i+1)+' · '+n+'</title></circle>';
 });
 svg.setAttribute('viewBox','0 0 '+w+' '+h);svg.innerHTML=shape;
}
new ResizeObserver(()=>draw(latest?.history||[])).observe(el('chart'));
for(const b of all('[data-key]'))b.onclick=()=>{
 metric=b.dataset.key;all('[data-key]').forEach(x=>x.classList.toggle('selected',x===b));draw(latest?.history||[]);
};
function gpu(c,i){
 let used=Number.isFinite(c.used)?c.used.toFixed(2):'—',bar=c.used?Math.min(100,c.used/c.total*100):0;
 const slot=Number.isInteger(c.bus)?'PCI '+String(c.bus).padStart(2,'0'):'GPU '+(i+1);
 return '<article class="card"><div class="gpuhead"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="2" y="5" width="20" height="13" rx="2"/><circle cx="8" cy="11.5" r="2.8"/><circle cx="16" cy="11.5" r="2.8"/><path d="M7 18v3h10v-3"/></svg><b>Intel Arc A770</b><small>'+slot+'</small></div>'+
 '<div class="mem">'+(c.engineOnly?'引擎显存':'专用显存')+'<span><b>'+used+'</b> / '+num(c.total,2)+' GiB</span></div><div class="meter"><i style="width:'+bar+'%"></i></div>'+
 '<div class="stats"><span>'+num(c.temp)+' °C</span><span>'+num(c.watts,1)+' W</span><span>'+num(c.mhz)+' MHz</span></div></article>';
}
function paint(s){
 const first=!latest, change=latest?.status!==s.status;latest=s;
 if(first||!edited&&names.some(([k])=>val(k)!==s.config[k])||!edited&&val('ctx')!==s.config.ctx)fill(s.config);
 if(change)hint();
 el('state').textContent=({off:'未运行',starting:'启动中',ready:'运行中',busy:'正在生成',stopping:'正在停止'})[s.status];
 el('state').className=['ready','busy'].includes(s.status)?'ok':'';
 el('platform').textContent=s.platform.toUpperCase()+'　/　S842　/　TP2';
 el('model').textContent='双 A770　·　'+(s.loaded||s.config).ctx/1024+'K 上下文　·　'+(s.draft==='bl-mix'?'Mix DFlash2':'DBlaze');
 const off=s.status==='off';
 const occupied=off&&s.boards.some(g=>g.used>2);
 el('notice').textContent=s.issue||(!s.server?'还未构建引擎，请先按 README 编译。':occupied?'检测到显卡已有占用，读数为整卡用量。请等显存释放后启动。':s.note);
 el('endpoint').textContent='127.0.0.1:'+s.port+'/v1';
 el('power').textContent=off?'▶　启动引擎':s.status==='starting'?'取消加载':'停止引擎';
 el('power').classList.toggle('stop',!off);
 el('power').disabled=s.status==='stopping'||s.fetching||occupied||off&&(!s.server||!!s.issue||!!s.model.missing.length);
 el('downloads').hidden=!s.model.missing.length&&!s.fetching&&!s.work;
 el('progress').textContent=(s.model.installed/2**30).toFixed(2)+' / '+(s.model.total/2**30).toFixed(2)+' GiB · '+s.model.missing.length+' 个文件待下载';
 el('percent').value=100*s.model.installed/s.model.total;
 el('receipt').textContent=s.work||'从 Hugging Face 获取固定版本，支持续传，完成后校验 SHA-256。';
 el('install').disabled=s.fetching||!off;el('install').textContent=s.fetching?'处理中…':s.model.missing.length?'下载并校验':'重新校验';
 el('cards').innerHTML=[0,1].map(i=>gpu(s.boards[i]||{},i)).join('');
 const r=s.history.at(-1)||{};
 for(const k of all('[data-key]'))k.querySelector('b').textContent=num(r[k.dataset.key],{rate:2,accepted:1,ttft:0}[k.dataset.key]);
 draw(s.history);
 el('send').disabled=sending||s.status!=='ready'||!el('prompt').value.trim();
 if(!sending&&(el('output').hidden||!s.history.length))el('usage').textContent=s.status==='ready'?'Ctrl + Enter 发送':s.status==='busy'?'等待上一次请求完成':'先启动引擎，再发送请求';
}
let tick=0;
async function update(){
 const i=++tick;
 try{const s=await (await fetch('/api/state')).json();if(i===tick)paint(s)}
 catch{if(i===tick){el('notice').textContent='控制台连接中断，请检查启动窗口';el('power').disabled=el('send').disabled=true}}
}
el('prompt').oninput=()=>{el('send').disabled=sending||latest?.status!=='ready'||!el('prompt').value.trim()};
el('prompt').onkeydown=e=>{if(e.ctrlKey&&e.key==='Enter'&&!e.isComposing)el('send').click()};
el('send').onclick=async()=>{
 if(sending)return;
 if(edited){announce('请先保存参数或还原改动，再试跑');return}
 sending=true;el('send').disabled=true;el('usage').textContent='等待首字…';el('output').textContent='';el('output').hidden=false;
 try{
  const res=await post('chat',{prompt:el('prompt').value}),stream=res.body.pipeThrough(new TextDecoderStream());
  let pending='',done=false;
  for await(const block of stream){
   const lines=(pending+block).split('\n');pending=lines.pop();
   for(const line of lines)if(line){
    const data=JSON.parse(line);
    if(data.error)throw Error(data.error);
    if(data.delta){el('output').append(document.createTextNode(data.delta));el('usage').textContent='生成中…'}
    if(data.result){const r=data.result;done=true;el('usage').textContent='输入 '+r.prompt+'　输出 '+r.tokens+'　·　首字 '+r.ttft+' ms'}
   }
  }
  if(!done)throw Error('连接中断')
 }catch(e){announce(e.message);el('usage').textContent='请求未完成'}
 finally{sending=false;await update()}
};
update();setInterval(update,1250);
