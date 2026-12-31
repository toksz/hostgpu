'use strict';
const $ = id => document.getElementById(id);
const words = {
 edit:'Bearbeiten|Edit image|Edytuj',create:'Erstellen|Create|Utwórz',settings:'Einstellungen|Settings|Ustawienia',
 reset:'Zurücksetzen|Reset|Resetuj',engine:'Bildmodell|Image model|Model obrazu',model:'Gewichte|Weights|Wagi',
 size:'Format|Size|Format',region:'Bildbereich|Edit region|Obszar edycji',auto:'Automatisch|Automatic|Automatycznie',
 manual:'Pinsel|Paint|Pędzel',target:'Objekt im Original|Original object|Obiekt na zdjęciu',
 hint:'Englischer Begriff für das vorhandene Objekt.|Name the existing object in English.|Wpisz angielską nazwę obecnego obiektu.',
 brush:'Pinselgröße|Brush size|Rozmiar pędzla',eraser:'Radierer|Eraser|Gumka',clear:'Leeren|Clear|Wyczyść',
 count:'Varianten|Variants|Warianty',go:'Generieren|Generate|Generuj',replace:'Bild wechseln|Replace image|Zmień obraz',
 upload:'Bild auswählen|Choose image|Wybierz obraz',before:'Vorher|Before|Przed',after:'Nachher|After|Po',
 copy:'Kopieren|Copy|Kopiuj',assist:'✧ Verfeinern|✧ Refine|✧ Dopracuj',negative:'Negativer Prompt|Negative prompt|Negatywny prompt',
 history:'Diese Sitzung|This session|Ta sesja',library:'Prompt-Bibliothek|Prompt library|Biblioteka promptów',
 random:'Zufall|Shuffle|Losuj',login:'Verbinden|Connect|Połącz',cancel:'Abbrechen|Cancel|Anuluj',
 explain:'Der Studio-Schlüssel bleibt nur bis zum Neuladen im Speicher dieses Tabs.|Your studio key stays in this tab until reload.|Klucz studia pozostaje w pamięci karty do odświeżenia.',
 ready:'Verbunden|Connected|Połączono',search:'Stichwörter suchen …|Find keywords …|Szukaj słów …',
 selected:'ausgewählt|selected|wybrano',empty:'Noch keine Ergebnisse|No results yet|Brak wyników',
 emptyEdit:'Bild hier ablegen|Drop an image here|Upuść obraz tutaj',emptyNew:'Dein neues Bild|Your new image|Twój nowy obraz',
 newHint:'Beschreibe dein Motiv oder wähle einen Look.|Describe a scene or choose a look.|Opisz scenę lub wybierz styl.',
 preview:'Arbeitsfläche|Canvas|Obszar roboczy',no:'Keine|None|Brak',strength:'Stärke|Strength|Siła',
 editHint:'Gewünschten Bildbereich auf Englisch beschreiben …|Describe the desired result in English …|Opisz pożądany efekt po angielsku …',
 prompt:'Bitte einen Prompt eingeben.|Enter a prompt.|Wpisz prompt.',needImage:'Bitte ein Bild auswählen.|Choose an image.|Wybierz obraz.',
 needTarget:'Objekt angeben oder Maske zeichnen.|Name the object or paint a mask.|Podaj obiekt lub namaluj maskę.',
 invalid:'Ungültige Eingabe|Invalid input|Nieprawidłowe dane',busy:'In Arbeit …|Working …|Przetwarzanie …',
 saved:'Kopiert|Copied|Skopiowano',queue:'GPU-Warteschlange|GPU queue|Kolejka GPU',done:'Fertig|Done|Gotowe',
 large:'Maximal 20 MP, Upload unter 32 MiB.|Max 20 MP, upload under 32 MiB.|Maks. 20 MP, poniżej 32 MiB.',
 offline:'Assistent nicht konfiguriert|Assistant not configured|Asystent nieskonfigurowany',
 again:'Prompt wiederherstellen|Restore prompt|Przywróć prompt',capture:'Auswahl in Prompt übernehmen|Insert selected keywords|Dodaj słowa do promptu'
};
let lang=0, cfg=null, token='', creating=false, manual=false, erase=false, busy=false;
let source=null, displayed=null, selected=new Set(), profile='quality', historyList=[], groups=[];
const t=k=>words[k].split('|')[lang];
const mode=()=>creating?'create':$('mode').value;
const looks=[['Dusk','0:3 1:1 2:5 9:5'],['Noir','0:4 1:2 2:4 10:3'],['Neon','0:3 1:5 8:1 9:2'],['Forest','0:2 1:3 8:3 9:0']];
const flat=()=>groups.flatMap((g,i)=>g.items.map((v,j)=>({id:i+':'+j,v})));
const chosen=()=>flat().filter(x=>selected.has(x.id));
const composed=()=>[$('prompt').value.trim(),...chosen().map(x=>x.v[1])].filter(Boolean).join(', ');
function button(label,fn){
 const b=document.createElement('button');b.textContent=label;b.onclick=fn;return b;
}
function showStatus(s,bad=false){$('status').textContent=s;$('status').classList.toggle('bad',bad)}
function library(){
 const open=new Set([...$('groups').children].filter(x=>x.open).map(x=>x.dataset.id));
 const first=!$('groups').children.length;
 $('groups').replaceChildren();$('picked').replaceChildren();
 const q=$('search').value.toLowerCase().trim();
 groups.forEach((g,i)=>{
  const d=document.createElement('details'),head=document.createElement('summary'),chips=document.createElement('div');
  d.dataset.id=String(i);d.open=q!==''||open.has(String(i))||(first&&i<3);
  head.textContent=g.name[lang];chips.className='chips';
  let count=0;
  g.items.forEach((v,j)=>{
   const id=i+':'+j,on=selected.has(id);
   const toggle=()=>{on?selected.delete(id):selected.add(id);library()};
   if(on){count++;$('picked').append(button(v[lang]+' ×',toggle))}
   if(q&&!v.join(' ').toLowerCase().includes(q)&&!g.name.join(' ').toLowerCase().includes(q))return;
   const el=button(v[lang],toggle);el.title=v[1];el.setAttribute('aria-pressed',String(on));chips.append(el);
  });
  const stat=document.createElement('small');stat.textContent=count+' / '+g.items.length;head.append(stat);
  d.append(head,chips);if(chips.children.length)$('groups').append(d);
 });
 $('total').textContent=selected.size+' '+t('selected')+' · '+composed().length+'/2000';
 if(selected.size)$('picked').append(button(t('capture'),()=>{if(composed().length>2000)return showStatus(t('invalid'),true);$('prompt').value=composed();selected.clear();library()}));
}
function labels(){
 document.documentElement.lang=$('lang').value.toLowerCase();
 document.querySelectorAll('[data-i]').forEach(x=>x.textContent=t(x.dataset.i));
 $('access').textContent=t(token?'ready':'login');$('connect').classList.toggle('on',!!token);
 $('search').placeholder=t('search');$('viewTitle').textContent=t('preview');
 $('assist').disabled=!!cfg&&!cfg.enhance;$('assist').title=cfg&&!cfg.enhance?t('offline'):'';
 $('lora').options[0].text=t('no');
 library();gallery();settings();
}
function settings(){
 const fill=mode()==='fluxfill';
 $('edit').classList.toggle('active',!creating);$('create').classList.toggle('active',creating);
 $('engineLabel').hidden=$('region').hidden=creating;
 $('fill').hidden=!fill;$('format').hidden=!creating;$('negLabel').hidden=fill;
 $('strengthLabel').hidden=fill&&!$('lora').value;
 $('adapter').textContent=(fill?'LoRA':creating?'MOSS T2I LoRA':'MOSS Edit LoRA')+' · '+t('strength');
 $('weight').textContent=Number($('strength').value).toFixed(2);
 $('viewTitle').textContent=creating?'MOSS · Text to Image':t('preview');
 $('emptyTitle').textContent=t(creating?'emptyNew':'emptyEdit');
 $('emptyHint').textContent=creating?t('newHint'):'PNG, JPG, WebP · 20 MP';
 $('upload').hidden=creating;$('prompt').placeholder=t(creating?'newHint':'editHint');
 $('auto').classList.toggle('active',!manual);$('manual').classList.toggle('active',manual);
 $('eraser').classList.toggle('active',erase);$('brushes').hidden=!manual;$('targetLabel').hidden=manual;
 $('profiles').replaceChildren();
 for(const k of ['fast','balanced','quality','ultra']){
  const b=button(k[0].toUpperCase()+k.slice(1),()=>{profile=k;settings()});
  b.classList.toggle('active',k===profile);$('profiles').append(b);
 }
 const def=cfg?.defaults[profile==='ultra'?'quality':profile]?.model;
 $('model').options[0].text=def?'Auto · '+def.replace('flux1-fill-dev-','').replace('.gguf',''):'Auto';
 $('steps').textContent=(cfg?.profiles[profile]??{fast:12,balanced:16,quality:24,ultra:40}[profile])+' steps';
 $('paint').hidden=!manual||creating||!!displayed;
 $('replace').hidden=creating||!source;
}
async function request(path,data,key=token){
 const res=await fetch('api/'+path,{method:data?'POST':'GET',headers:{Authorization:'Bearer '+key},body:data});
 const json=await res.json().catch(()=>({}));
 if(!res.ok)throw Error(json.error?.message||('HTTP '+res.status));
 return json;
}
function login(){ $('error').textContent='';$('login').showModal() }
$('connect').onclick=login;
$('close').onclick=()=>$('login').close();
$('auth').onsubmit=async e=>{
 e.preventDefault();
 try{
  const k=$('key').value.trim(),c=await request('config',null,k);
  token=k;cfg=c;$('key').value='';$('login').close();
  for(const [id,items] of [['model',c.models],['lora',c.loras]]){
   $(id).replaceChildren(new Option('', ''),...items.map(v=>new Option(v,v)));
  }
  labels();showStatus('');poll();
 }catch(err){$('error').textContent=err.message}
};
$('login').onclose=()=>$('key').value='';
$('lang').onchange=()=>{lang=$('lang').selectedIndex;labels()};
$('search').oninput=library;$('prompt').oninput=library;
$('clear').onclick=()=>{selected.clear();library()};
$('random').onclick=()=>{
 selected.clear();
 for(const i of [0,1,2,9,10])selected.add(i+':'+Math.floor(Math.random()*groups[i].items.length));
 library();
};
for(const [look,ids] of looks)$('looks').append(button(look,()=>{selected=new Set(ids.split(' '));library()}));
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText(composed());showStatus(t('saved'))}catch{showStatus('Clipboard requires HTTPS',true)}};
function fit(){
 const img=creating?$('result'):$('photo'),stage=$('stage');
 if(!img.naturalWidth)return;
 const scale=Math.min(stage.clientWidth/img.naturalWidth,stage.clientHeight/img.naturalHeight);
 $('frame').style.width=img.naturalWidth*scale+'px';$('frame').style.height=img.naturalHeight*scale+'px';
}
new ResizeObserver(fit).observe($('stage'));
$('photo').onload=$('result').onload=fit;
function compare(){ $('result').style.clipPath='inset(0 '+(100-$('slide').value)+'% 0 0)' }
$('slide').oninput=compare;
function view(item=null){
 displayed=item;
 const src=creating?null:source;
 $('frame').hidden=!src&&!item;$('drop').hidden=!$('frame').hidden;
 $('photo').hidden=!src;$('result').hidden=$('save').hidden=!item;$('compare').hidden=!item||!src;
 if(src)$('photo').src=src.url;else $('photo').removeAttribute('src');
 if(item)$('result').src=item.url;else $('result').removeAttribute('src');
 $('dimensions').textContent=item?'Seed '+item.seed:src?src.w+' × '+src.h:'';
 $('slide').value=100;compare();settings();fit();
}
function setMode(create){creating=create;view();showStatus('')}
$('create').onclick=()=>setMode(true);$('edit').onclick=()=>setMode(false);
$('mode').onchange=()=>view();
$('model').append(new Option('Auto',''));$('lora').append(new Option('',''));
$('lora').onchange=$('strength').oninput=settings;
$('auto').onclick=()=>{manual=false;view()};$('manual').onclick=()=>{manual=true;view()};
$('eraser').onclick=()=>{erase=!erase;settings()};
const canvas=$('paint'),ctx=canvas.getContext('2d',{willReadFrequently:true});
$('clearMask').onclick=()=>ctx.clearRect(0,0,canvas.width,canvas.height);
let drawing=false;
function draw(e,start){
 const rect=canvas.getBoundingClientRect(),x=(e.clientX-rect.x)*canvas.width/rect.width,y=(e.clientY-rect.y)*canvas.height/rect.height;
 ctx.lineWidth=Number($('radius').value)*canvas.width/rect.width;ctx.lineCap='round';ctx.lineJoin='round';
 ctx.globalCompositeOperation=erase?'destination-out':'source-over';ctx.strokeStyle='#bd74ff';
 if(start){ctx.beginPath();ctx.moveTo(x,y)}
 ctx.lineTo(x+.001,y);ctx.stroke();ctx.beginPath();ctx.moveTo(x,y);
}
canvas.onpointerdown=e=>{drawing=true;canvas.setPointerCapture(e.pointerId);draw(e,true)};
canvas.onpointermove=e=>{if(drawing)draw(e,false)};
canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=()=>{drawing=false};
function hasPaint(){
 for(let row=0;row<canvas.height;row+=64){
  const px=ctx.getImageData(0,row,canvas.width,Math.min(64,canvas.height-row)).data;
  for(let i=3;i<px.length;i+=4)if(px[i]>127)return true;
 }
 return false;
}
async function maskBlob(){
 const c=document.createElement('canvas');c.width=canvas.width;c.height=canvas.height;
 const g=c.getContext('2d');g.fillRect(0,0,c.width,c.height);g.globalCompositeOperation='destination-out';g.drawImage(canvas,0,0);
 return new Promise(resolve=>c.toBlob(resolve));
}
function collect(){
 const live=new Set(historyList.flatMap(x=>[x.url,x.source?.url]));live.add(source?.url);live.add(displayed?.url);
 for(const u of urls)if(!live.has(u)){URL.revokeObjectURL(u);urls.delete(u)}
}
const urls=new Set();
function objectUrl(blob){const url=URL.createObjectURL(blob);urls.add(url);return url}
async function load(file){
 if(!file||busy)return;
 try{
  if(!['image/png','image/jpeg','image/webp'].includes(file.type)||file.size>=32*1024*1024)throw Error(t('large'));
  const bitmap=await createImageBitmap(file);
  const w=bitmap.width,h=bitmap.height;bitmap.close();
  if(w*h>20000000||Math.min(w,h)<64)throw Error(t('large'));
  source={file,url:objectUrl(file),w,h};canvas.width=w;canvas.height=h;
  setMode(false);collect();
 }catch(err){showStatus(err.message,true)}
}
$('upload').onclick=$('replace').onclick=()=>$('file').click();
$('file').onchange=()=>{load($('file').files[0]);$('file').value=''};
$('stage').ondragover=e=>{e.preventDefault();$('stage').classList.add('over')};
$('stage').ondragleave=()=>$('stage').classList.remove('over');
$('stage').ondrop=e=>{e.preventDefault();$('stage').classList.remove('over');load(e.dataTransfer.files[0])};
function gallery(){
 $('gallery').replaceChildren();
 if(!historyList.length){const el=document.createElement('small');el.textContent=t('empty');$('gallery').append(el)}
 for(const item of historyList){
  const b=button('',()=>{
   source=item.source;creating=item.mode==='create';manual=item.manual;profile=item.profile;
   $('mode').value=creating?'fluxfill':item.mode;selected.clear();
   for(const id of ['size','prompt','negative','target','seed','strength','model','lora'])$(id).value=item[id];
   canvas.width=source?.w||1;canvas.height=source?.h||1;
   if(item.paint){const im=new Image();im.onload=()=>{if(displayed===item)ctx.drawImage(im,0,0)};im.src=item.paint}
   view(item);library();
  });
  const img=new Image();img.src=item.url;img.alt='Seed '+item.seed;b.title=t('again')+' · '+item.seed;b.append(img);$('gallery').append(b);
 }
}
$('save').onclick=()=>{if(displayed){const a=document.createElement('a');a.href=displayed.url;a.download='hostgpu-'+displayed.seed+'.png';a.click()}};
$('wipe').onclick=()=>{historyList=[];view();gallery();collect()};
$('reset').onclick=()=>{
 for(const id of ['prompt','negative','target','seed','model','lora','search'])$(id).value='';
 $('size').selectedIndex=0;$('strength').value=1;$('n').value=1;manual=erase=false;profile='quality';selected.clear();
 $('clearMask').click();view();library();showStatus('');
};
let timer;
async function poll(){
 if(!token||!busy)return;
 try{const q=await request('queue');if(busy)showStatus(t('queue')+' · '+q.pending+' + '+q.running+(q.steps?' · '+q.step+'/'+q.steps:''))}catch{}
}
async function submit(assist){
 if(busy)return;
 if(!token)return login();
 const prompt=composed();
 if(!prompt)return showStatus(t('prompt'),true);
 if(prompt.length>2000||!$('seed').checkValidity())return showStatus(t('invalid'),true);
 if(!assist&&!creating&&!source)return showStatus(t('needImage'),true);
 if(!assist&&!creating&&!manual&&!$('target').value.trim())return showStatus(t('needTarget'),true);
 const state={prompt,mode:mode(),profile,source:creating?null:source,manual:manual&&!creating};
 for(const id of ['negative','target','size','model','lora','strength','n','seed'])state[id]=$(id).value;
 if(creating||manual)state.target='';
 const data=new FormData();
 for(const [k,v] of Object.entries(state))if(typeof v==='string')data.append(k,v);
 busy=true;showStatus(t('busy'));$('go').disabled=true;
 for(const el of document.querySelectorAll('#controls,article,#library,header'))el.inert=true;
 try{
  if(state.source&&(!assist||cfg.vision))data.append('image',source.file);
  if(!assist&&state.manual){
   if(!hasPaint())throw Error(t('needTarget'));
   const mask=await maskBlob();if(!mask||mask.size+source.file.size>32*1024*1024-16000)throw Error(t('large'));
   data.append('mask',mask,'mask.png');state.paint=canvas.toDataURL();
  }
  if(!assist){poll();timer=setInterval(poll,4000)}
  const res=await request(assist?'assist':'render',data);
  if(assist){
   $('prompt').value=res.prompt;selected.clear();library();
   if(!creating&&!manual&&res.target)$('target').value=res.target;
   if(mode()!=='fluxfill'&&!$('negative').value)$('negative').value=res.negative;
  }else{
   const added=res.images.map((b64,i)=>{
    const bytes=Uint8Array.from(atob(b64),x=>x.charCodeAt(0));
    return {...state,seed:res.seeds[i],url:objectUrl(new Blob([bytes],{type:'image/png'}))};
   });
   historyList=[...added,...historyList].slice(0,12);view(added[0]);gallery();collect();
  }
  showStatus(t('done'));
 }catch(err){showStatus(err.message,true)}
 finally{clearInterval(timer);busy=false;$('go').disabled=false;for(const el of document.querySelectorAll('#controls,article,#library,header'))el.inert=false}
}
$('go').onclick=()=>submit(false);$('assist').onclick=()=>submit(true);
fetch('keywords.json').then(r=>r.json()).then(data=>{groups=data;labels();view()}).catch(()=>showStatus('keywords.json unavailable',true));
