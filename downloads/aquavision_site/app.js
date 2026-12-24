'use strict';
const rec=$('rec'),tip=$('tip'),latest=$('latest'),badge=$('badge');
let writer=null,start=0,seq=0,round=1,order=fixedDigits,atEnd=false;
const clock=s=>String(floor(s/60)).padStart(2,'0')+':'+String(floor(s%60)).padStart(2,'0');
const scene=$('scene'),gateMode=()=>scene.value==='gates';
const lead=document.querySelector('.lead'),guide=document.querySelector('ol'),intro=lead.textContent,steps=guide.innerHTML;
scene.onchange=()=>{
 lead.textContent=gateMode()?'选练 · 用前视相机采集不同距离和角度的门框画面。数字识别仍是唯一考核任务。':intro;
 guide.innerHTML=gateMode()?'<li>保持前视，点击<strong>开始录像</strong>。</li><li>按 <kbd>W</kbd> 靠近门架，<kbd>A</kbd> / <kbd>D</kbd> 左右移动。</li><li>点击<strong>停止录像</strong>，下载视频。</li>':steps;
 $('shuffle').hidden=gateMode();document.querySelector('.strip').hidden=gateMode();back()
};
function choose(v){
 if(writer)return;
 view=v;
 for(const id of ['front','down'])$(id).setAttribute('aria-pressed',String(id===view));
 tip.textContent=gateMode()?(v==='front'?'已对准门架，可开始录像。':'下视用于观察池底。'):view==='down'?'准备就绪，直接点击开始录像。':'前视用于观察方向。拍数字请切回下视。'
}
for(const id of ['front','down'])$(id).onclick=()=>choose(id);
function back(){
 if(writer)return;
 reset();atEnd=false;if(gateMode())body.position.set(0,1.32,6);choose(gateMode()?'front':'down')
}
$('reset').onclick=back;
$('shuffle').onclick=()=>{
 if(writer)return;
 let next;
 do{
  next=[0,1,2,3,4,5,6,7,8,9];
  for(let i=9;i>0;i--){const k=floor(Math.random()*(i+1));[next[i],next[k]]=[next[k],next[i]]}
 }while(next.join()===order.join());
 order=next;setDigits(order);round++;back();tip.textContent='已打乱顺序和倾角，回到第一块牌。'
};
const caps=[...document.querySelectorAll('kbd')];
function key(e,pressed){
 if(e.altKey||e.metaKey||e.ctrlKey||e.target.tagName==='VIDEO')return;
 const k=e.code==='Space'?' ':e.code.replace('Key','').toLowerCase();
 if(!['w','a','s','d','r','f','q','e','t','g',' '].includes(k))return;
 e.preventDefault();
 if(pressed&&e.target.tagName==='SELECT')e.target.blur();
 if(k===' ')halt();else if(pressed)keys.add(k);else keys.delete(k);
}
window.addEventListener('keydown',e=>key(e,true));
window.addEventListener('keyup',e=>key(e,false));
window.addEventListener('blur',halt);
function lock(on){
 for(const id of ['scene','reset','shuffle','front','down','water'])$(id).disabled=on;
 rec.disabled=false;rec.classList.toggle('on',on);rec.textContent=on?'■　停止录像':'●　开始录像';
 badge.classList.toggle('on',on);badge.textContent=on?'●　录像中':'●　实时预览'
}
function clip(blob,name,seconds,reason){
 if(!blob.size){tip.textContent='没有录到画面，请重试。';return}
 const url=URL.createObjectURL(blob);
 latest.href=url;latest.download=name;latest.hidden=false;
 const line=document.createElement('div');line.className='clip';
 const label=document.createElement('span'),play=document.createElement('button'),a=document.createElement('a'),video=document.createElement('video');
 label.textContent=scene.selectedOptions[0].text+' · 第 '+seq+' 段 · '+(view==='down'?'下视':'前视')+' · '+water.selectedOptions[0].text+' · '+clock(seconds)+' · '+(blob.size/1e6).toFixed(1)+' MB';
 a.href=url;a.download=name;a.textContent='下载';video.controls=true;video.hidden=true;video.preload='none';video.src=url;
 play.textContent='预览';play.onclick=()=>{video.hidden=!video.hidden;if(video.hidden)video.pause();else video.play();play.textContent=video.hidden?'预览':'收起'};
 line.append(label,play,a,video);$('list').prepend(line);$('clips').hidden=false;
 tip.textContent=reason+'请下载，刷新后录像会丢失。'
}
function stop(reason='已保存。'){
 if(writer?.state!=='recording')return;
 writer.reason=reason;writer.seconds=(performance.now()-start)/1000;writer.stop();halt();rec.disabled=true;rec.textContent='正在保存…'
}
function record(){
 if(writer){stop();return}
 let stream;
 try{
  const mimeType=['video/webm;codecs=vp8','video/webm'].find(m=>MediaRecorder.isTypeSupported(m));
  if(!mimeType)throw Error();
  stream=cam.captureStream(30);
  const w=writer=new MediaRecorder(stream,{mimeType,videoBitsPerSecond:6500000}),chunks=[];
  w.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
  w.onerror=()=>{w.reason='编码中断，可能只保存了部分录像。'};
  w.onstop=()=>{
   stream.getTracks().forEach(t=>t.stop());writer=null;lock(false);
   clip(new Blob(chunks,{type:'video/webm'}),scene.value+'-'+round+'-'+view+'-'+water.value+'-'+Date.now()+'.webm',w.seconds||0,w.reason||'录制结束。')
  };
  start=performance.now();draw(start);w.start(1000);seq++;lock(true);latest.hidden=true;
  tip.textContent='正在录制。按住 W 前进，空格刹停。'
 }catch{stream?.getTracks().forEach(t=>t.stop());writer=null;lock(false);tip.textContent='无法启动录制，请用新版 Edge 或 Chrome 打开。'}
}
document.addEventListener('visibilitychange',()=>{if(document.hidden){halt();stop('切到后台，已提前停止。')}});
rec.onclick=record;
function frame(t){
 draw(t);
 const distance=clamp(4.88-body.position.z,0,8);
 $('progress').style.width=distance/8*100+'%';$('hud').textContent=distance.toFixed(1)+' / 8 m';
 if(!gateMode()&&!atEnd&&distance>=7.74){atEnd=true;halt();tip.textContent=writer?'已到绳尾附近，点击停止录像。':'已到绳尾附近，可回到起点重录。'}
 if(distance<7.4)atEnd=false;
 if(writer){const sec=max(0,(t-start)/1000);$('time').textContent=clock(sec);if(sec>=180)stop('已达 3 分钟上限。')}
 else $('time').textContent='00:00';
 for(const k of caps)k.classList.toggle('on',keys.has(k.textContent.toLowerCase()));
 requestAnimationFrame(frame)
}
back();frame(performance.now());rec.disabled=false;
