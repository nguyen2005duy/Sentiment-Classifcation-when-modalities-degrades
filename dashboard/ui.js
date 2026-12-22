'use strict';
const $ = id => document.getElementById(id);
const names = {C:'Sạch',V:'Che mặt',A:'Lọc tiếng',T:'Thay lời',VA:'Mặt + tiếng',VT:'Mặt + lời',AT:'Tiếng + lời',VAT:'Cả ba'};
const metrics = {uar:'UAR',acc2:'Accuracy',macro_f1:'Macro-F1',ece:'ECE'};
const sets = {'CMU-MOSEI':'MOSEI',MELD:'MELD'};
const faces = {mask:'Che mặt · S1',visible:'Mặt gốc',absent:'Bỏ nhánh hình ảnh'};
const splits = {beam:'Kiểm thử',holdout:'Xác thực'};
const fmt = n => n.toFixed(2).replace('.',',');
const pct = n => fmt(n)+'%';
const sign = n => (n>=0.005?'+':n<=-0.005?'−':'')+fmt(Math.abs(n));
const deltaClass = (d,m) => Math.abs(d)<0.005?'':(m==='ece' ? d<0 : d>0)?'good':'bad';
const options = (id,label,list,val) => '<label for="'+id+'">'+label+'</label><select id="'+id+'">'+
  Object.entries(list).map(([v,t])=>'<option value="'+v+'" '+(v===val?'selected':'')+'>'+t+'</option>').join('')+'</select>';
const segments = (key,title,items,val) => '<div class="label">'+title+'</div><div class="seg" role="group" aria-label="'+title+'">'+
  Object.entries(items).map(([v,t])=>'<button id="'+key+v+'" data-do="'+key+':'+v+'" aria-pressed="'+(v===val)+'">'+t+'</button>').join('')+'</div>';
const dot = (color,label) => '<span><i class="dot" style="background:'+color+'"></i>'+label+'</span>';
const bar = (n,max,color) => '<div class="track"><div class="bar" style="background:'+color+';width:'+(100*n/max)+'%"></div></div>';
const card = (title,value,detail,type='') => '<div class="box stat '+type+'"><h3>'+title+'</h3><div class="value">'+value+'</div><small>'+detail+'</small></div>';
const defaults = () => ({ds:'MELD',model:'all',condition:'VAT',metric:'uar',split:'beam',view:'mask',arch:'all'});
let state = defaults(), tab = 'f';
function toggle(code,letter){
  return ['V','A','T'].filter(x=>code.includes(x)!==(letter===x)).join('')||'C';
}
function controls(){
  const s=state;
  let html='<h2>Thiết lập thí nghiệm</h2>'+segments('ds','Bộ dữ liệu',sets,s.ds);
  if(tab==='f'){
    html+=options('model','Mô hình',{all:'Trung bình 3 mô hình',Softmax:'Softmax',TMC:'TMC','EF-TMC':'EF-TMC'},s.model)+
      '<small>'+(s.model==='all'?'3 mô hình × 3 lần khởi tạo':'Trung bình 3 lần khởi tạo')+'</small>'+
      '<div class="divider"></div><h3>Đầu vào suy giảm</h3>';
    for(const [code,title,sub] of [['V','Hình ảnh','Che mặt bằng khẩu trang S1'],['A','Âm thanh','Lọc thông thấp 3,2 kHz'],['T','Văn bản','Whisper từ tiếng đã lọc']]){
      html+='<button class="switch" role="switch" id="sw'+code+'" data-do="toggle:'+code+'" aria-checked="'+s.condition.includes(code)+'"><span><b>'+title+'</b><small>'+sub+'</small></span><i></i></button>';
    }
    html+='<div class="quick">'+['C','VAT'].map(c=>'<button id="preset'+c+'" data-do="condition:'+c+'" aria-pressed="'+(c===s.condition)+'">'+(c==='C'?'Dữ liệu sạch':'Bật cả ba')+'</button>').join('')+'</div>';
  }else{
    html+=segments('split','Tập đánh giá',splits,s.split)+options('view','Hình ảnh',faces,s.view)+
      options('arch','Mô hình',{all:'Trung bình 2 mô hình',TMC:'TMC',Softmax:'Softmax'},s.arch)+
      '<small>'+(s.arch==='all'?'2 mô hình × 6 lần khởi tạo':'Trung bình 6 lần khởi tạo')+'</small>'+
      '<div class="divider"></div><h3>Đổi nền âm ở 5 dB</h3><small>Giữ nguyên câu nói, thay nhiễu trắng bằng tiếng nói cạnh tranh ở từng đường xử lý.</small>'+
      '<details><summary>Cách đọc kết quả</summary><small>Văn bản: chỉ đổi đầu vào Whisper. Âm thanh: chỉ đổi đầu vào HuBERT. Mỗi nguồn dùng một phát ngôn. Hai lớp có trọng số bằng nhau.</small></details>';
  }
  $('controls').innerHTML=html;
}
function factorialPanel(){
  const {ds,model,condition:c,metric:m}=state;
  const rows=RESULTS.factorial[ds][model],active=rows[c],clean=rows.C;
  const max=m==='ece'?Math.max(5,Math.ceil(Math.max(...Object.values(rows).map(r=>r.ece))/4)*4):100;
  const count=ds==='MELD'?'989':'2.137';
  $('title').textContent='Ảnh hưởng của suy giảm đầu vào';
  $('subtitle').textContent=ds+' · '+count+' đoạn kiểm thử · '+(model==='all'?'Trung bình 3 mô hình':model)+' · '+c+' — '+names[c];
  let html='<div class="metrics" aria-live="polite">';
  for(const [key,title] of Object.entries(metrics)){
    const d=active[key]-clean[key];
    const detail=c==='C'?'Mốc dữ liệu sạch':'<b class="'+deltaClass(d,key)+'">'+sign(d)+'</b> điểm % so với C';
    html+=card(title,pct(active[key]),detail,key===m?'primary':'');
  }
  html+='</div><div class="box chart"><div class="line"><h2>So sánh 8 điều kiện</h2>'+
    options('metric','Chỉ số biểu đồ',metrics,m).replace(/<label[^>]*>.*?<\/label>/,'').replace('<select','<select aria-label="Chỉ số biểu đồ"')+
    '</div><div class="legend">'+dot('var(--blue)','Mốc sạch')+dot('var(--teal)','Đang chọn')+'<span>'+ (m==='ece'?'ECE thấp hơn là tốt hơn':'Giá trị cao hơn là tốt hơn')+'</span></div>'+
    '<div class="row axis"><span>Điều kiện</span><div class="scale">'+[0,1,2,3,4].map(i=>'<span>'+String(max*i/4).replace('.',',')+'</span>').join('')+'</div><span>'+metrics[m]+'</span><span>Δ điểm %</span></div>';
  for(const [code,label] of Object.entries(names)){
    const v=rows[code][m],d=v-clean[m],current=code===c;
    const color=code==='C'?'var(--blue)':current?'var(--teal)':'#acbfd9';
    html+='<button id="row'+code+'" class="row '+(current?'selected':'')+'" data-do="condition:'+code+'" aria-pressed="'+current+'"><span><b>'+code+'</b><span class="detail">'+label+'</span></span>'+
      bar(v,max,color)+'<span>'+pct(v)+'</span><span class="'+deltaClass(d,m)+'">'+(code==='C'?'—':sign(d))+'</span></button>';
  }
  const change=active[m]-clean[m];
  let summary=c==='C'?'Đây là mốc so sánh. Bật từng đầu vào hoặc chọn một hàng trên biểu đồ.':
    '<b>'+metrics[m]+' '+(Math.abs(change)<.005?'gần như không đổi':(change<0?'giảm ':'tăng ')+fmt(Math.abs(change))+' điểm phần trăm')+'</b> so với mốc sạch. '+pct(active.flips)+' dự đoán đổi nhãn.';
  return html+'<div class="insight" aria-live="polite">'+summary+'</div></div>';
}
function noiseRow(ds){
  return RESULTS.crossed[[state.split,ds,state.view,state.arch].join('/')];
}
function noisePanel(){
  const {ds,arch,split,view}=state,r=noiseRow(ds);
  $('title').textContent='Đường nào làm dự đoán đổi nhãn nhiều hơn?';
  $('subtitle').textContent=ds+' · '+splits[split]+' · '+r.n+' nguồn · '+faces[view]+' · '+(arch==='all'?'TMC và Softmax':arch);
  let html='<div class="metrics" aria-live="polite">'+card('Qua văn bản',pct(r.text),'Đổi nền ở Whisper')+
    card('Qua âm thanh',pct(r.audio),'Đổi nền ở HuBERT')+card('Chênh lệch',sign(r.difference),'Điểm phần trăm','primary')+'</div>';
  html+='<div class="box chart"><div class="line"><h2>Tỷ lệ đổi nhãn theo bộ dữ liệu</h2><span class="sub">Thang đo 0–30%</span></div><div class="legend">'+dot('var(--blue)','Văn bản')+dot('var(--purple)','Âm thanh trực tiếp')+'</div>';
  for(const dataset of Object.keys(sets)){
    const q=noiseRow(dataset);
    html+='<button class="group" id="group'+dataset+'" aria-pressed="'+(ds===dataset)+'" data-do="ds:'+dataset+'"><div class="line"><strong>'+dataset+' · '+q.n+' nguồn</strong><span class="chip">'+(ds===dataset?'✓ ':'')+sign(q.difference)+' điểm %</span></div>';
    for(const [k,title,color] of [['text','Văn bản','var(--blue)'],['audio','Âm thanh','var(--purple)']]){
      html+='<div class="mini"><span>'+title+'</span>'+bar(q[k],30,color)+'<strong>'+pct(q[k])+'</strong></div>';
    }
    html+='</button>';
  }
  const ci=r.ci?'Khoảng tin cậy 98,75% của chênh lệch trên '+sets[ds]+' là <b>'+fmt(r.ci[0])+' đến '+fmt(r.ci[1])+' điểm phần trăm</b>. ':'';
  return html+'<div class="insight">'+ci+'Đổi nhãn có thể sửa lỗi cũ hoặc tạo lỗi mới.</div></div>';
}
function render(){
  const focusId=document.activeElement?.id;
  for(const k of ['f','n']) $('tab-'+k).setAttribute('aria-pressed',tab===k);
  controls();
  $('result').className=tab==='n'?'noise':'';
  $('result').innerHTML=tab==='f'?factorialPanel():noisePanel();
  if(focusId) $(focusId)?.focus({preventScroll:true});
}
function csvRows(){
  const {ds,model,split,view,arch}=state;
  if(tab==='f')return [['dataset','model','condition','uar_pct','accuracy_pct','macro_f1_pct','ece_pct','flips_pct','uar_delta_pp'],
    ...Object.entries(RESULTS.factorial[ds][model]).map(([code,r])=>[ds,model,code,r.uar,r.acc2,r.macro_f1,r.ece,r.flips,r.uar-RESULTS.factorial[ds][model].C.uar])];
  return [['dataset','split','view','model','n','text_pct','audio_pct','gap_pp'],...Object.keys(sets).map(k=>{
    const r=noiseRow(k);return [k,split==='beam'?'test':'validation',view,arch,r.n,r.text,r.audio,r.difference];
  })];
}
function download(){
  const csv=csvRows().map(row=>row.join(',')).join('\r\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}));
  a.download=tab==='f'?state.ds+'-'+state.model+'.csv':'noise-'+state.split+'-'+state.view+'-'+state.arch+'.csv';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
}
function act(action){
  const [key,v]=action.split(':');
  if(key==='tab')tab=v;
  else if(key==='reset')state=defaults();
  else if(key==='toggle')state.condition=toggle(state.condition,v);
  else if(key==='source')return $('info').showModal();
  else if(key==='close')return $('info').close();
  else if(key==='export')return download();
  else if(Object.hasOwn(state,key))state[key]=v;
  render();
}
document.addEventListener('click',e=>{const el=e.target.closest('button[data-do]');if(el)act(el.dataset.do)});
document.addEventListener('change',e=>{if(e.target.tagName==='SELECT')act(e.target.id+':'+e.target.value)});
render();
