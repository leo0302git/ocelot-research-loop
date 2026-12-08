const $=s=>document.querySelector(s), fmt=x=>x==null?'待评估':Number(x).toFixed(5).replace(/0$/,'');
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const colors={v2:'#1768a1',v3:'#087b65',opus:'#82479b',fable:'#ad4625'};
const lineName=l=>({opus:'Opus v3',fable:'Fable v3'})[l]||l.toUpperCase();
const initialLine=new URLSearchParams(location.search).get('line');
let chartLine=Object.hasOwn(colors,initialLine)?initialLine:'all';
let data,metric='test',selected;
function render(){
  const {states,runs}=data;
  $('#stamp').textContent='最近同步　'+new Date(data.updated).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false})+'　北京时间';
  $('#cards').innerHTML=Object.keys(states).map(l=>{
    const best=runs.find(r=>r.id===states[l].selected),s=states[l];
    return '<div class="card" style="--accent:'+colors[l]+'"><b>'+lineName(l)+' · 已选模型 test mF1</b><strong>'+fmt(best?.test)+'</strong><p>选中第 '+(best?.num??'—')+' 轮 · 最近记录第 '+Number(s.latest.split('-')[2])+' 轮'+(s.epoch?' · epoch '+s.epoch:'')+'</p>'+(s.latest_change?'<details><summary>本轮改动</summary><p>'+esc(s.latest_change)+'</p></details>':'')+'</div>';
  }).join('')+'<div class="card" style="--accent:#9a6133"><b>SegFormer · 论文参照</b><strong>0.7262</strong><p>OCELOT 官方测试集 · 论文最优配置</p></div>';
  chart(); ledger();
}
function chart(){
 const rows=data.runs.filter(r=>r[metric]!=null && (chartLine==='all'||r.line===chartLine)),vals=rows.map(r=>r[metric]);
 const lo=Math.floor(Math.min(.69,...vals)*100)/100-.01,hi=Math.max(.74,...vals)+.005;
 const max=Math.max(1,...rows.map(r=>r.num)),x=n=>53+800*n/max,y=v=>204-170*(v-lo)/(hi-lo);
 let s='<svg viewBox="0 0 900 242" role="group" aria-label="逐轮 mF1">';
 for(let i=0;i<5;i++){let v=lo+(hi-lo)*i/4;s+='<path d="M53 '+y(v)+'h800" stroke="#dfe7e2"/><text x="5" y="'+(y(v)+4)+'">'+v.toFixed(3)+'</text>'}
 for(let n=0;n<=max;n+=Math.max(1,Math.ceil(max/8)))s+='<text x="'+x(n)+'" y="230" text-anchor="middle">'+n+'</text>';
 if(metric==='test')for(const [v,label] of [[.7262,'论文最优'],[.7066,'联合模型'],[.6939,'仅细胞图']]){
 s+='<path d="M53 '+y(v)+'h800" stroke="#a27751" stroke-dasharray="4 6"/><text x="57" y="'+(y(v)-4)+'">'+label+' '+v+'</text>'}
 for(const l of Object.keys(data.states)){
 const a=rows.filter(r=>r.line===l);
 if(!a.length)continue;
 s+='<polyline fill="none" stroke="'+colors[l]+'" stroke-width="'+(l==='opus'?3.5:2)+'" opacity="'+(l==='opus'?1:.65)+'" points="'+a.map(r=>x(r.num)+','+y(r[metric])).join(' ')+'"/>';
 for(const r of a)s+='<circle tabindex="0" role="button" data-id="'+r.id+'" cx="'+x(r.num)+'" cy="'+y(r[metric])+'" r="'+(r.id===selected?6:4)+'" fill="'+colors[l]+'"><title>'+r.id+' · '+fmt(r[metric])+'</title></circle>';
 }
 for(const line of ['opus','fable']){
   const latest=rows.filter(r=>r.line===line).at(-1);
   if(!latest)continue;
   const endX=x(latest.num),right=endX>730;
   s+='<text class="curve-end" style="fill:'+colors[line]+'" x="'+(endX+(right?-8:8))+'" y="'+(y(latest[metric])+(line==='fable'?15:-10))+'" text-anchor="'+(right?'end':'start')+'">'+lineName(line)+' · '+fmt(latest[metric])+'</text>';
 }
 if(chartLine!=='all' && !rows.length){
   s+='<text x="450" y="32" text-anchor="middle">'+lineName(chartLine)+' · 等待首个评估结果</text>';
 }
 document.querySelectorAll('[data-line]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.line===chartLine));
 $('#chart').innerHTML=s+'</svg>';$('#unit').textContent=metric==='test'?'虚线为三项论文测试结果':'验证集 mF1';
}
function select(id,fromChart=false){selected=id;if(fromChart){$('#line').value='';$('#status').value='';$('#q').value='';$('#ledger').scrollIntoView()}ledger();chart()}
function ledger(){
 const rows=data.runs.filter(r=>(!$('#line').value||r.line===$('#line').value)&&(!$('#status').value||($('#status').value==='accepted'?r.accepted:r.stage==='screen'))&&[r.id,r.change,r.hypothesis,String(r.num)].join(' ').toLowerCase().includes($('#q').value.trim().toLowerCase())).reverse();
 if(!rows.some(r=>r.id===selected))selected=rows[0]?.id;
 $('#list').innerHTML=rows.map(r=>'<button class="row" data-id="'+r.id+'" aria-current="'+(selected===r.id)+'"><b>'+lineName(r.line)+' / '+String(r.num).padStart(3,'0')+'　'+fmt(r.test)+'</b><small>'+esc(r.change||r.hypothesis||'无候选改动')+'</small></button>').join('')||'没有符合条件的轮次';
 const r=rows.find(r=>r.id===selected);if(!r){$('#detail').innerHTML='';return}
 const dir='audit/'+r.id+'/';
 const bars=[['背景细胞',r.bc],['肿瘤细胞',r.tc]].filter(a=>a[1]!=null).map(([name,n])=>'<div class="bar"><span>'+name+'</span><i><em style="width:'+100*n+'%"></em></i><b>'+fmt(n)+'</b></div>').join('');
 const base=data.runs.find(o=>o.line===r.line&&o.num===0);
 const delta=r.test!=null&&base?.test!=null ? r.test-base.test:null;
 const gain=delta==null?'':'<p class="delta">相对本线基线 · 测试 mF1 '+(delta>=0?'+':'')+delta.toFixed(5)+'</p>';

 $('#detail').innerHTML='<small>'+lineName(r.line)+'　/　'+({full:'完整训练',screen:'8 epoch 初筛',failed:'运行失败'}[r.stage]||r.stage)+'</small><h3>第 '+r.num+' 轮 · '+(r.accepted?'保留模型':'未入选')+'</h3><div class="score">VAL '+fmt(r.val)+'　 TEST '+fmt(r.test)+'</div>'+gain+(bars?'<label>验证集分类 F1</label>'+bars:'')+[['为什么试',r.hypothesis],['这一轮改了什么',r.change],['实验前的预期',r.expected_effect]].filter(a=>a[1]).map(([k,v])=>'<label>'+k+'</label><p>'+esc(v)+'</p>').join('')+'<a href="'+dir+'record.json">审计记录 ↗</a>'+(r.stage==='failed'?'':'<a href="'+dir+'model.py">模型代码 ↓</a><a href="'+dir+'config.json">训练配置 ↓</a>');
}
document.querySelector('.legend').addEventListener('click',e=>{
 const button=e.target.closest('[data-line]');
 if(button && data){chartLine=button.dataset.line;chart()}
});
document.addEventListener('click',e=>{let el=e.target.closest('[data-id],[data-m]');if(!el)return;if(el.dataset.id){select(el.dataset.id,!!el.closest('svg'));return}metric=el.dataset.m;document.querySelectorAll('[data-m]').forEach(b=>b.setAttribute('aria-pressed',b===el));chart()});
$('#chart').onkeydown=e=>{if(['Enter',' '].includes(e.key)&&e.target.dataset.id){e.preventDefault();select(e.target.dataset.id,true)}};
['#line','#status','#q'].forEach(s=>$(s).oninput=()=>{ledger();chart()});
async function refresh(){try{let r=await fetch('results.json',{cache:'no-cache'});if(!r.ok)throw Error();let d=await r.json();if(data?.updated===d.updated)return;data=d;render()}catch{$('#stamp').textContent='同步暂不可用，请稍后刷新'}}
refresh();setInterval(refresh,120000);
const c=$('#tissue'),ctx=c.getContext('2d');c.width=740;c.height=440;
let seed=729;function rand(){seed=(1664525*seed+1013904223)>>>0;return seed/4294967296}
for(let i=0;i<250;i++){let x=rand()*740,y=rand()*440,a=rand()*4,t=rand()*10+4;ctx.save();ctx.translate(x,y);ctx.rotate(a);ctx.strokeStyle=i%4?'#60ae9b80':'#b6dfa2ad';ctx.fillStyle=i%4?'#4c9e8a30':'#8dd4a42c';ctx.beginPath();ctx.ellipse(0,0,t*2.3,t,0,0,7);ctx.stroke();ctx.fill();ctx.fillStyle='#a1dbac75';ctx.beginPath();ctx.ellipse(0,0,t*.7,t*.44,0,0,7);ctx.fill();ctx.restore()}
