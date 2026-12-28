"use strict";

// Only successful turns go back to the model. The server has no transcript store.
const thread=el('thread'), promptBox=el('prompt'), sendButton=el('send');
const sessionKey='arclume.dialogue.1', digits=new Intl.NumberFormat('zh-CN');
let turns=[], preview=null, live={}, previewTimer, revision=0, pendingCount=null;
let active=null, abortedNodes=[], following=true, previewError='', startTime=0, busyStatus='';
function restore(){
 try{
  const rows=JSON.parse(sessionStorage.getItem(sessionKey)||'[]');
  if(Array.isArray(rows)&&rows.every(t=>typeof t?.question==='string'&&typeof t?.answer==='string'&&
    Number.isInteger(t.stats?.prompt)&&Number.isInteger(t.stats?.tokens)))turns=rows;
 }catch{}
}
function remember(){
 try{
  sessionStorage.removeItem(sessionKey);
  if(turns.length)sessionStorage.setItem(sessionKey,JSON.stringify(turns));
 }catch{announce('浏览器存储空间不足，当前对话只能保留到刷新前')}
}
function dialogue(question){
 const items=[];
 for(const t of turns){
  items.push({role:'user',content:t.question},{role:'assistant',content:t.answer});
 }
 items.push({role:'user',content:question});
 return items;
}
function element(tag,cls,text){
 const node=document.createElement(tag);
 if(cls)node.className=cls;
 if(text!==undefined)node.textContent=text;
 return node;
}
function scrollLatest(){
 following=true;thread.scrollTop=thread.scrollHeight;el('bottom').hidden=true;
}
thread.onscroll=()=>{
 following=thread.scrollHeight-thread.scrollTop-thread.clientHeight<52;
 el('bottom').hidden=following;
};
el('bottom').onclick=scrollLatest;
new ResizeObserver(()=>{if(following)scrollLatest()}).observe(thread);
function showText(container,text){
 // Model output is text only. Render fenced code and simple emphasis without interpreting HTML.
 const parts=text.split('```');
 container.replaceChildren();
 for(let i=0;i<parts.length;i++){
  if(i%2){
   const code=element('code','',parts[i].replace(/^[\w+#.-]{0,28}\r?\n/,''));
   const pre=element('pre');pre.append(code);container.append(pre);
  }else{
   const spans=parts[i].split('**');
   for(let j=0;j<spans.length;j++){
    if(j%2&&j+1<spans.length)container.append(element('strong','',spans[j]));
    else container.append(document.createTextNode((j%2?'**':'')+spans[j]));
   }
  }
 }
}
function bubble(kind,text=''){
 const isUser=kind==='user',root=element('article','message '+kind);
 const head=element('div','byline'),name=element('b','',isUser?'你':'弧光');
 if(!isUser){
  const mark=element('img');mark.src='/mark.svg';mark.alt='';head.append(mark);
 }
 const label=element('small'),content=element('div','body',text);
 const copy=element('button','quiet copy','复制');
 copy.hidden=!text;
 copy.onclick=async()=>{
  try{await navigator.clipboard.writeText(text);copy.textContent='已复制';setTimeout(()=>copy.textContent='复制',1400)}
  catch{announce('浏览器未允许复制，请手动选择文字')}
 };
 head.append(name,label,copy);
 root.append(head,content);
 if(isUser&&text.length>1000){
  content.classList.add('fold');
  const more=element('button','link','展开长文本');
  more.onclick=()=>{more.textContent=content.classList.toggle('fold')?'展开长文本':'收起'};
  root.append(more);
 }
 el('messages').append(root);
 el('intro').hidden=true;
 return {root,content,label,finish(answer,r){
  text=answer;copy.hidden=false;
  showText(content,answer);
  label.textContent=digits.format(r.tokens)+' 词元'+(Number.isFinite(r.rate)?' · '+num(r.rate,2)+' tok/s':'')+' · 首字 '+r.ttft+' ms'+
    (r.finish==='length'?' · 已达输出上限':'');
 }};
}
function chatError(text=''){
 el('chatError').textContent=text;
 el('chatError').hidden=!text;
}
function windowSize(){return latest?.loaded?.ctx||latest?.config.ctx||0}
function budget(){
 const cap=windowSize(),draft=!!promptBox.value.trim()&&!sending;
 const last=turns.at(-1)?.stats;
 let used=last?last.prompt+last.tokens:0;
 let title='上下文占用';
 if(sending){
  used=Number.isFinite(live.prompt)?live.prompt+(live.tokens||0):null;
  title=live.ttft!=null?'上下文占用':'本轮输入';
 }else if(draft){
  used=preview?.prompt??null;
  title='预计输入占用';
 }
 const known=Number.isFinite(used)&&cap>0;
 const reserve=draft&&known?latest.config.limit:0;
 const over=known?Math.max(0,used+reserve-cap):0;
 const percent=known?100*used/cap:0;
 el('usageMode').textContent=title;
 el('budget').classList.toggle('warning',!!over||percent>=90);
 el('used').textContent=known?digits.format(used):'—';
 el('capacity').textContent=' / '+(cap?digits.format(cap):'—')+' 词元';
 el('fraction').textContent=known?(percent>0&&percent<.01?'<0.01%':num(percent,percent<1?2:1)+'%'):'—';
 const meter=el('ctxBar');
 meter.firstChild.style.width=Math.min(percent,100)+'%';
 meter.firstChild.style.minWidth=percent>0?'2px':'0';
 meter.setAttribute('aria-valuemax',cap||1);
 if(known)meter.setAttribute('aria-valuenow',Math.min(used,cap));else meter.removeAttribute('aria-valuenow');
 const display=sending?live:last;
 el('speedMode').textContent=sending?'实时解码':last?'本轮平均':'解码速度';
 el('speed').textContent=num(display?.rate,2);
 el('speed').classList.toggle('generating',sending&&Number.isFinite(live.rate));
 return over;
}
function refreshChat(){
 if(!latest)return;
 const hasDraft=!!promptBox.value.trim(),over=budget();
 const activeEngine=latest.status==='ready';
 const last=turns.at(-1)?.stats;
 el('rounds').textContent=turns.length+' 轮';
 el('fresh').disabled=sending||(!turns.length&&!abortedNodes.length&&!hasDraft);
 sendButton.textContent=sending?'停止生成':'发送';
 sendButton.classList.toggle('interrupt',sending);
 sendButton.disabled=sending?!active||active.signal.aborted:!activeEngine||!hasDraft||!!over;
 const hint=el('usage');
 hint.classList.toggle('warning',!!over);
 if(sending){
  const elapsed=Math.max(0,(performance.now()-startTime)/1000);
  hint.textContent=busyStatus||(live.ttft==null?'等待首字 · '+num(elapsed,1)+' s':
    '首字 '+live.ttft+' ms'+(Number.isFinite(live.tokens)?' · 已生成 '+digits.format(live.tokens)+' 词元':''));
 }else if(!activeEngine)hint.textContent=latest.status==='busy'?'正在处理其他请求':'启动引擎后即可发送';
 else if(edited)hint.textContent='请先保存或还原参数';
 else if(over)hint.textContent='超出 '+digits.format(over)+' 词元，请缩短消息、调低输出上限或新建对话';
 else if(hasDraft&&!preview)hint.textContent=previewError||'正在计算输入词元…';
 else if(hasDraft)hint.textContent='预留 '+digits.format(latest.config.limit)+' 词元输出 · Ctrl + Enter 发送';
 else if(last)hint.textContent='输入 '+digits.format(last.prompt)+' · 输出 '+digits.format(last.tokens)+' · Ctrl + Enter 发送';
 else hint.textContent='Ctrl + Enter 发送';
}
function resetPreview(){
 ++revision;clearTimeout(previewTimer);
 if(pendingCount)pendingCount.controller.abort();
 pendingCount=null;preview=null;previewError='';
}
function measure(){
 if(preview||pendingCount)return pendingCount?.promise;
 const id=revision, controller=new AbortController();
 const promise=post('count',{messages:dialogue(promptBox.value)},controller.signal)
  .then(r=>r.json()).then(v=>{if(id===revision)preview=v})
  .catch(e=>{if(id===revision)previewError=e.message})
  .finally(()=>{if(id===revision){pendingCount=null;refreshChat()}});
 pendingCount={promise,controller};
 return promise;
}
promptBox.oninput=()=>{
 resetPreview();chatError();
 if(promptBox.value.trim()&&latest?.server&&!latest.model.missing.length){
  previewTimer=setTimeout(measure,promptBox.value.length>50000?500:250);
 }
 refreshChat();
};
promptBox.onkeydown=e=>{
 if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!e.isComposing&&!sending){e.preventDefault();sendButton.click()}
};
function removeAborted(){
 for(const node of abortedNodes)node.remove();
 abortedNodes=[];
}
el('fresh').onclick=()=>{
 if(sending)return;
 if(!window.confirm('清空本页的对话和草稿，开始新对话？'))return;
 resetPreview();turns=[];remember();removeAborted();chatError();
 el('messages').replaceChildren();el('intro').hidden=false;
 promptBox.value='';refreshChat();scrollLatest();promptBox.focus();
};
function expand(on){
 el('chat').classList.toggle('full',on);
 document.body.classList.toggle('expanded',on);
 const b=el('expand');
 b.setAttribute('aria-pressed',String(on));
 b.title=on?'退出展开（Esc）':'展开对话';
 b.setAttribute('aria-label',b.title);
 if(following)scrollLatest();
}
el('expand').onclick=()=>expand(!el('chat').classList.contains('full'));
document.addEventListener('keydown',e=>{if(e.key==='Escape')expand(false)});
async function streamAnswer(messages,answer,signal){
 const response=await post('chat',{messages},signal);
 const stream=response.body.pipeThrough(new TextDecoderStream());
 let pending='',result=null,text='';
 const node=document.createTextNode('');
 answer.content.append(node);
 for await(const block of stream){
  const lines=(pending+block).split('\n');pending=lines.pop();
  for(const line of lines){
   if(!line)continue;
   const data=JSON.parse(line);
   if(data.error)throw Error(data.error);
   if(data.delta){
    text+=data.delta;node.appendData(data.delta);
    answer.label.textContent='正在生成';
   }
   if(data.progress){
    live={prompt:live.prompt,...data.progress};
    refreshChat();
    for(const button of all('[data-key]')){
     const k=button.dataset.key;
     button.querySelector('b').textContent=num(live[k],{rate:2,accepted:1,ttft:0}[k]);
    }
   }
   if(data.result)result=data.result;
  }
  if(following)scrollLatest();
 }
 if(!result||!text.trim()||!Number.isInteger(result.prompt)||!Number.isInteger(result.tokens))throw Error('回答未完成');
 return {text,result};
}
sendButton.onclick=async()=>{
 if(sending){
  if(active){
   busyStatus='正在停止…';active.abort();refreshChat();
  }
  return;
 }
 if(edited){announce('请先保存参数或还原改动');return}
 if(latest?.status!=='ready'||!promptBox.value.trim())return;
 const question=promptBox.value, id=revision;
 clearTimeout(previewTimer);
 if(!preview&&!previewError)await measure();
 if(sending||revision!==id||edited||latest?.status!=='ready'||budget())return;
 const messages=dialogue(question);
 live={prompt:preview?.prompt};startTime=performance.now();busyStatus='';
 active=new AbortController();
 sending=true;promptBox.value='';promptBox.readOnly=true;
 resetPreview();removeAborted();chatError();
 const user=bubble('user',question),answer=bubble('assistant');
 answer.label.textContent='正在读取上下文…';
 refreshChat();scrollLatest();
 const clock=setInterval(refreshChat,250);
 try{
  const {text,result}=await streamAnswer(messages,answer,active.signal);
  answer.finish(text,result);
  turns.push({question,answer:text,stats:result});remember();
 }catch(e){
  const stopped=active.signal.aborted;
  answer.label.textContent=stopped?'已停止 · 未加入上下文':'未完成 · 未加入上下文';
  abortedNodes=[user.root,answer.root];
  promptBox.value=question;
  chatError(stopped?'已保留问题，可修改后重新发送。':e.message+'。本轮未加入上下文，问题已保留。');
 }finally{
  clearInterval(clock);sending=false;active=null;promptBox.readOnly=false;
  if(promptBox.value.trim())previewTimer=setTimeout(measure,200);
  if(following)scrollLatest();
  refreshChat();await update();
  if(document.activeElement===sendButton||document.activeElement===document.body)promptBox.focus({preventScroll:true});
 }
};
restore();
for(const t of turns){
 bubble('user',t.question);
 bubble('assistant').finish(t.answer,t.stats);
}
scrollLatest();
update();setInterval(update,1250);
