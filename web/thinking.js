'use strict';
const el=id=>document.getElementById(id);
const names={fast:'轻快',balanced:'平衡',deep:'深入'};
const levels={off:'Off',low:'Low',medium:'Medium',high:'High'};
const tier=['low','medium','high'];
const fields=[...tier,'temperature','top_p','top_k','reserve'];
const presets=document.querySelectorAll('[data-preset]');
const nonce=document.querySelector('meta[name=arc]').content;
const root=document.documentElement;
root.classList.toggle('dark',localStorage.arcTheme==='dark'||(!localStorage.arcTheme&&matchMedia('(prefers-color-scheme: dark)').matches));
el('theme').onclick=()=>{root.classList.toggle('dark');localStorage.arcTheme=root.classList.contains('dark')?'dark':'light'};
let current,draft,busy=false,stale=false;
async function request(route='thinking',data={}){
 const r=await fetch('/access/'+route,{method:'POST',headers:{'X-Arclume':nonce,'Content-Type':'application/json'},body:JSON.stringify(data)});
 const value=await r.json();
 if(!r.ok)throw new Error(value.error?.message||'连接失败');
 return value;
}
function dirty(){return !!draft&&JSON.stringify(draft)!==JSON.stringify(current.config)}
function status(msg='',error=false){
 el('status').textContent=msg;
 el('status').classList.toggle('error',error);
}
function alertBox(msg){el('problem').textContent=msg;el('problem').hidden=!msg}
function refreshControls(){
 const changed=dirty();
 el('undo').disabled=!changed||busy;
 el('apply').disabled=!changed||busy||stale;
 el('apply').textContent=busy?'保存中…':'保存并启用';
 for(const button of presets)button.disabled=busy;
 for(const element of el('settings').querySelectorAll('input,#reset'))element.disabled=busy;
 if(stale)status('其他页面已保存更改。放弃本页更改可载入最新值。',true);
 else status(changed?'尚未保存 · 将启用「'+names[draft.active]+'」':'当前配置已保存 · 修改后从下一次请求生效');
}
function syncInput(key){
 const value=el(key).valueAsNumber;
 draft.profiles[draft.active][key]=Number.isFinite(value)?value:null;
 if(tier.includes(key)&&Number.isFinite(value))el('slide-'+key).value=value;
 refreshControls();
}
function show(){
 for(const button of presets)button.setAttribute('aria-pressed',String(button.dataset.preset===draft.active));
 el('title').textContent=names[draft.active]+' · 思考预算';
 for(const key of fields){
  const value=draft.profiles[draft.active][key];
  el(key).value=value??'';
  if(tier.includes(key))el('slide-'+key).value=value??1;
 }
 refreshControls();
}
function recent(row){
 if(!row)return;
 el('when').textContent=new Date(row.time*1000).toLocaleTimeString('zh-CN',{hour12:false});
 el('recent').textContent=names[row.profile]+' · '+levels[row.level];
 el('details').textContent=row.budget?'分配上限 '+row.budget.toLocaleString('en-US')+' tokens · 非实际用量':'本次请求已关闭思考';
}
function setup(value){
 current=value;draft=structuredClone(value.config);stale=false;
 el('settings').hidden=false;
 el('state').classList.add('ok');
 el('state').textContent='已启用 · '+names[draft.active];
 alertBox(value.warning);recent(value.last);show();
}
function createRows(map){
 for(const key of tier){
  const row=document.createElement('div');row.className='budget';
  const text=document.createElement('b');text.textContent=levels[key];
  const wire=document.createElement('code');wire.textContent=map[key];
  const number=document.createElement('input');
  Object.assign(number,{id:key,type:'number',min:'1',max:'65536',step:'1',required:true});
  number.setAttribute('aria-label',levels[key]+' 思考上限');
  const slide=document.createElement('input');
  Object.assign(slide,{id:'slide-'+key,type:'range',min:'0',max:'65536',step:'256'});
  slide.setAttribute('aria-label',levels[key]+' 快速调整');
  slide.oninput=()=>{number.value=Math.max(1,slide.valueAsNumber);syncInput(key)};
  row.append(text,wire,slide,number);el('levels').append(row);
 }
 for(const key of fields)el(key).oninput=()=>syncInput(key);
}
async function poll(){
 if(busy)return;
 try{
  const value=await request();
  if(busy)return;
  if(!current){createRows(value.levels);setup(value)}
  else if(value.revision!==current.revision){
   if(dirty()){stale=true;refreshControls()}
   else setup(value);
  }
  recent(value.last);
  el('state').classList.add('ok');el('state').textContent='已启用 · '+names[value.config.active];
  alertBox(value.warning);
 }catch{el('state').classList.remove('ok');el('state').textContent='未连接';alertBox('无法连接本机预设服务，请检查弧光是否已启动并刷新此页。')}
}
for(const button of presets)button.onclick=()=>{draft.active=button.dataset.preset;show()};
el('reset').onclick=()=>{draft.profiles[draft.active]=structuredClone(current.factory[draft.active]);show()};
el('undo').onclick=async()=>{
 if(stale){try{setup(await request())}catch{status('载入失败，请刷新。',true)}}
 else{draft=structuredClone(current.config);show()}
};
el('settings').onsubmit=async event=>{
 event.preventDefault();
 if(busy||stale||!dirty())return;
 for(const [key,v] of Object.entries(draft.profiles)){
  if(Object.values(v).includes(null)||v.low>v.medium||v.medium>v.high){
   draft.active=key;show();status('请补齐「'+names[key]+'」参数并确保 Low ≤ Medium ≤ High。',true);return;
  }
 }
 busy=true;refreshControls();
 try{
  const result=await request('thinking',{config:draft,revision:current.revision});
  busy=false;setup(result);status('「'+names[draft.active]+'」已启用 · 下次请求生效');
 }catch(e){busy=false;refreshControls();status(e.message,true)}
};
window.addEventListener('beforeunload',event=>{if(dirty()){event.preventDefault();event.returnValue=''}});
request('info').then(info=>{el('lan').hidden=!info.lan}).catch(()=>{});
poll();setInterval(poll,4000);
