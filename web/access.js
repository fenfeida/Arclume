'use strict';
const el=id=>document.getElementById(id);
const nonce=document.querySelector('meta[name=arc]').content;
let info,lan=false,revealed=false,hideTimer,toastTimer,pending=false;
const isDark=()=>document.documentElement.classList.contains('dark');
document.documentElement.classList.toggle('dark',localStorage.arcTheme==='dark'||(!localStorage.arcTheme&&matchMedia('(prefers-color-scheme: dark)').matches));
el('theme').onclick=()=>{document.documentElement.classList.toggle('dark');localStorage.arcTheme=isDark()?'dark':'light'};
function notify(message){
 el('toast').textContent=message;el('toast').hidden=false;clearTimeout(toastTimer);
 toastTimer=setTimeout(()=>el('toast').hidden=true,4200);
}
async function request(name,data={}){
 const r=await fetch('/access/'+name,{method:'POST',headers:{'X-Arclume':nonce,'Content-Type':'application/json'},body:JSON.stringify(data)});
 const obj=await r.json();
 if(!r.ok)throw Error(obj.error?.message||'请求失败');
 return obj;
}
function conceal(){
 clearTimeout(hideTimer);revealed=false;
 el('secret').textContent='arc-••••••••••••'+(info?.suffix||'');
 el('reveal').textContent='显示';
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)conceal()});
function result(message='',error=false){
 el('result').textContent=message;el('result').classList.toggle('error',error);
}
function paint(data){
 const first=!info, changed=first||info.lan!==data.lan||info.suffix!==data.suffix;
 info=data;
 if(first)lan=!!data.lan;
 if(changed){conceal();result()}
 el('state').textContent=data.online?'引擎已就绪':'等待引擎启动';
 el('state').classList.toggle('ok',data.online);
 el('local').setAttribute('aria-pressed',String(!lan));
 el('network').setAttribute('aria-pressed',String(lan));
 el('connection').hidden=lan&&!data.lan;
 el('disabled').hidden=!el('connection').hidden;
 el('trust').hidden=!lan;
 const url=lan?data.lan:data.local;
 el('url').textContent=url;el('model').textContent=data.model;
 el('badge').textContent=data.lan?'已开启':'关闭';
 el('badge').classList.toggle('on',!!data.lan);
 el('addresses').replaceChildren(...data.addresses.map(a=>new Option(a,a)));
 el('nic').disabled=!!data.lan;
 if(data.interface)el('nic').value=data.interface;
 else if(!el('nic').value&&data.addresses.length===1)el('nic').value=data.addresses[0];
 el('scope').textContent=data.lan?'仅允许 '+data.allow+' 访问推理接口。控制台和密钥管理只在本机可用。':'选择本机地址和前缀。其他电脑还需主机防火墙放行对应的 HTTPS 端口。';
 el('toggle').disabled=pending;
 el('toggle').textContent=data.lan?'关闭局域网共享':'开启 HTTPS';
 el('toggle').classList.toggle('light',!!data.lan);
 el('warning').textContent=data.warning;
 el('fingerprint').textContent=data.fingerprint;
 el('kit').href=lan&&data.lan?'/client-lan.zip':'/client-local.zip';
 el('kit').textContent='下载'+(lan&&data.lan?'局域网':'本机')+'接入包 ↓';
 const setup=lan?'import ssl\nctx = ssl.create_default_context(cafile="arclume.pem")\n':'';
 const verify=lan?'verify=ctx, ':'';
 el('snippet').textContent=!url?'开启共享后显示局域网示例。':'import os\nfrom openai import OpenAI, DefaultHttpxClient\n'+setup+
  'client = OpenAI(\n    api_key=os.environ["ARCLUME_API_KEY"],\n    base_url="'+url+'",\n    http_client=DefaultHttpxClient('+verify+'trust_env=False),\n)\nreply = client.chat.completions.create(\n    model="'+data.model+'",\n    messages=[{"role": "user", "content": "你好"}],\n)\nprint(reply.choices[0].message.content)';
}
async function reload(){
 if(pending)return;
 try{const data=await request('info');if(!pending)paint(data)}
 catch{el('state').textContent='接入页已断开，请刷新';el('state').classList.remove('ok')}
}
for(const id of ['local','network']){
 el(id).onclick=()=>{if(!info)return;lan=id==='network';conceal();result();paint(info)};
}
el('reveal').onclick=async()=>{
 if(revealed){conceal();return}
 try{el('secret').textContent=(await request('key')).key;revealed=true;el('reveal').textContent='隐藏';hideTimer=setTimeout(conceal,20000)}
 catch(e){notify(e.message)}
};
async function copy(name){
 try{
  let text;
  if(name==='secret'||name==='config'){
   const key=(await request('key')).key;
   text=name==='secret'?key:JSON.stringify({base_url:el('url').textContent,api_key:key,model:info.model},null,2);
  }else text=el(name).textContent;
  await navigator.clipboard.writeText(text);
  notify(name==='secret'||name==='config'?'已复制，粘贴后请留意剪贴板中的密钥':'已复制');
 }catch(e){notify('复制失败，请手动复制')}
}
document.querySelectorAll('[data-copy]').forEach(b=>b.onclick=()=>copy(b.dataset.copy));
el('copyConfig').onclick=()=>copy('config');
el('check').onclick=async()=>{
 el('check').disabled=true;result('正在验证密钥和模型…');
 try{
  const r=await request('check',{lan});
  result((r.tls?'HTTPS 证书和密钥验证通过':'本机密钥验证通过')+' · '+r.model+' · '+(r.context/1024)+'K');
 }catch(e){result(e.message,true)}
 finally{el('check').disabled=false}
};
async function change(action,payload){
 pending=true;el('toggle').disabled=true;el('rotate').disabled=true;
 try{
  const data=await request(action,payload);
  if(action==='lan')lan=!!data.lan;
  paint(data);notify(action==='lan'?'共享设置已更新':'访问密钥已更新');
 }catch(e){notify(e.message)}
 finally{pending=false;el('toggle').disabled=false;el('rotate').disabled=false}
}
el('toggle').onclick=()=>{
 if(!info)return;
 const next=info.lan?'':el('nic').value.trim();
 if(!info.lan&&!next){notify('请填写本机内网地址和前缀');return}
 if(confirm(next?'在 '+next+' 启用带密钥的 HTTPS 推理接口，并在下次启动时保留？':'确认停止接受新的局域网请求？'))change('lan',{interface:next});
};
el('rotate').onclick=()=>{
 if(confirm('重置后旧密钥无法再用于新请求，所有客户端都需要更新。确定重置？'))change('rotate',{});
};
reload();setInterval(reload,5000);
