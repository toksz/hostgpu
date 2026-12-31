// Run from the repository root with Node 20+. Exercise the real UI module with
// a minimal DOM and test doubles for the HTTP transport and canvas surface.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const root = 'bridge/studio/';
const html = fs.readFileSync(root+'index.html','utf8');
const tags = JSON.parse(fs.readFileSync(root+'keywords.json','utf8'));
class Element {
  constructor(label='', value=''){
    this.value=value;this.children=[];this.style={};this.dataset={};
    this.classList={toggle(){},add(){},remove(){}};
  }
  get options(){return this.children}
  append(...els){this.children.push(...els)}
  replaceChildren(...els){this.children=els}
  getContext(){return {}}
  setAttribute(){}
  removeAttribute(){}
  close(){}
  checkValidity(){return true}
}
const ids={};
for(const [,id] of html.matchAll(/ id="([^"]+)"/g)){
  assert(!ids[id],id);
  ids[id]=new Element();
}
const labels=Array.from(html.matchAll(/data-i="([^"]+)"/g),m=>({dataset:{i:m[1]}}));
ids.lang.value='DE';ids.mode.value='fluxfill';ids.strength.value='1';
const sent=[];
const context=vm.createContext({
  document:{getElementById:id=>ids[id],createElement:()=>new Element(),
    querySelectorAll:s=>s==='[data-i]'?labels:[],documentElement:{}},
  ResizeObserver:class{observe(){}}, Option:Element, Image:Element,
  fetch:async (url,options)=>{
    sent.push({url,options});
    const result={
      'keywords.json':tags,
      'api/config':{models:['q8.gguf'],loras:[],defaults:{quality:{}},profiles:{quality:24},enhance:true},
      'api/assist':{prompt:'soft daylight',negative:'blur',target:'jacket'},
      'api/render':{images:['YQ=='],seeds:[44]},
      'api/queue':{pending:0,running:1}
    }[url];
    assert(result,url);
    return {ok:true,json:async()=>result};
  },FormData,Blob,URL,atob,setInterval,clearInterval
});
vm.runInContext(fs.readFileSync(root+'studio.js','utf8'),context);
setImmediate(async()=>{
  assert.equal(ids.groups.children.length,tags.length);
  for(const [index,code] of ['DE','EN','PL'].entries()){
    ids.lang.value=code;ids.lang.selectedIndex=index;ids.lang.onchange();
    assert(labels.every(el=>el.textContent?.length>0));
  }
  ids.looks.children[0].onclick();
  assert.match(vm.runInContext('composed()',context),/golden hour/);
  ids.key.value='sample';
  await ids.auth.onsubmit({preventDefault(){}});
  assert.equal(ids.key.value,'');
  assert.equal(ids.model.options.length,2);
  ids.create.onclick();
  ids.size.value='1024x1024';ids.n.value='1';
  await ids.assist.onclick();
  assert.equal(ids.prompt.value,'soft daylight');
  await ids.go.onclick();
  const body=sent.find(x=>x.url==='api/render').options.body;
  assert.equal(body.get('prompt'),'soft daylight');
  assert.equal(body.get('mode'),'create');
  assert.equal(ids.gallery.children[0].children[0].alt,'Seed 44');
  ids.wipe.onclick();
  assert.equal(vm.runInContext('historyList.length',context),0);
  console.log('Studio UI checks passed');
});
