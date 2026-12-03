'use strict';
// Views share the paired session. Read-only snapshots can paint before their refresh.
const desk={catalog:null,key:null,data:null,request:0,timer:null,poll:null,limits:{},selected:new Set(),cache:new Map(),filters:new Map()};
const reusableViews=new Set(['today','predictions','paper','performance','backtest','models','profit','nfl-report','radar']);
document.addEventListener('session-ended',()=>{clearTimeout(desk.timer);desk.request++;desk.cache.clear();desk.filters.clear();desk.data=null;desk.catalog=null;desk.selected.clear();$('panel-content').replaceChildren();});
function safeLink(value){try{const url=new URL(value);return url.protocol==='https:'&&!url.username?url.href:null;}catch{return null;}}
function display(value){if(value===null||value===undefined)return 'Unknown';if(Array.isArray(value))return value.map(display).join(' to ');if(typeof value==='object')return Object.entries(value).map(([k,v])=>`${k}: ${display(v)}`).join(' · ');if(typeof value==='boolean')return value?'Yes':'No';if(typeof value==='number')return Number.isInteger(value)?String(value):Number(value.toFixed(4)).toString();if(/^\d{4}-\d\d-\d\dT/.test(value))return when(value);return String(value).replace(/\*\*/g,'');}
async function catalog(){if(!desk.catalog)desk.catalog=state.me?.tabs||await api('/tabs');return desk.catalog;}
async function explore(){
  rememberFilters();showArea('explore','Your tools.','Choose what you want to do next.');clearTimeout(desk.timer);desk.request++;
  const target=$('view-catalog');target.replaceChildren(el('p','Loading tools…','muted'));
  try{const views=await catalog();target.replaceChildren();for(const [title,keys]of ViewCards.groups){const block=el('section');block.append(el('h2',title));const grid=el('div',undefined,'view-grid');for(const key of keys){const view=views.find(v=>v.id===key);if(!view)continue;const button=el('button',undefined,'view-tile');button.append(el('strong',view.title),el('span',view.description));button.addEventListener('click',()=>openTab(view.id));grid.append(button);}block.append(grid);target.append(block);}}catch(e){target.replaceChildren(el('p',e.message,'notice'));}
}
const filterIds=['panel-search','panel-sport','panel-book','panel-market','panel-result','panel-strategy','panel-replay','panel-section'];
function rememberFilters(){if(!desk.key||!desk.data)return;desk.filters.set(desk.key,Object.fromEntries([...filterIds.map(id=>[id,$(id).value]),['panel-history',$('panel-history').checked]]));}
function restoreFilters(){const saved=desk.filters.get(desk.key);if(!saved)return;for(const id of filterIds){const input=$(id);if(input.tagName!=='SELECT'||[...input.options].some(o=>o.value===saved[id]))input.value=saved[id]||'';}$('panel-history').checked=!!saved['panel-history'];}
async function openTab(key,refresh=false){
  rememberFilters();const serial=++desk.request;clearTimeout(desk.timer);desk.key=key;desk.data=null;desk.limits={};desk.selected.clear();
  const meta=(await catalog()).find(v=>v.id===key);if(serial!==desk.request)return;
  showArea('research',meta.title,meta.description,['predictions','paper'].includes(key)?key:'explore');
  $('panel-content').replaceChildren();$('panel-tools').hidden=true;$('panel-export').disabled=true;$('panel-status').textContent='Reading saved data… You can keep using the other views.';
  $('panel-search').value='';$('panel-history').checked=false;
  const cached=desk.cache.get(key);
  if(reusableViews.has(key)&&cached&&Date.now()-Date.parse(cached.generated_at)>=0&&Date.now()-Date.parse(cached.generated_at)<600000){
    desk.data=cached;setupFilters();restoreFilters();renderPanel();$('panel-export').disabled=false;
    $('panel-status').textContent='Showing saved snapshot from '+when(cached.generated_at)+' · checking for updates…';
  }
  let fetching=false;
  const schedule=delay=>{clearTimeout(desk.timer);if(serial===desk.request&&state.area==='research'&&!document.hidden)desk.timer=setTimeout(()=>poll(),delay);};
  async function poll(force=false){
    if(serial!==desk.request||state.area!=='research'||document.hidden||fetching)return;
    fetching=true;
    try{const data=await api('/panels/'+key+(force?'?refresh=true':''));if(serial!==desk.request||state.area!=='research')return;
      if(data.status==='loading'){schedule(900);return;}
      if(data.status==='error'){throw new Error(data.message);}
      const changed=desk.data?.generated_at!==data.generated_at||desk.data?.revision!==data.revision;
      desk.data=data;if(reusableViews.has(key))desk.cache.set(key,data);
      $('panel-status').textContent=(data.stale?'Showing previous snapshot from ':'Loaded ')+when(data.generated_at)+(data.refreshing?' · updating in background…':data.refresh_error?' · '+data.refresh_error:' · saved data');$('panel-export').disabled=false;
      if(key==='parlay')$('panel-status').textContent+=data.enrichment_pending?' · loading forecast details…':' · auto-updates while open';
      if(changed){const focused=document.activeElement,id=focused?.id,caret=focused?.selectionStart,scroll=window.scrollY;setupFilters();restoreFilters();renderPanel();if(key==='parlay'&&id?.startsWith('lab-')){const next=$(id);next?.focus({preventScroll:true});if(caret!=null&&next?.setSelectionRange)next.setSelectionRange(caret,caret);}if(key==='parlay')window.scrollTo(0,scroll);}
      if(data.refreshing||data.enrichment_pending)schedule(900);else if(key==='parlay')schedule(10000);else if(key==='today')schedule(30000);
    }catch(e){if(serial!==desk.request)return;$('panel-status').textContent=desk.data?'Could not refresh. Showing the saved snapshot from '+when(desk.data.generated_at)+'.':e.message;if(!desk.data)$('panel-content').replaceChildren(el('p','Refresh this view to retry. Your other views and notifications remain available.','notice'));if(key==='parlay')schedule(10000);}
    finally{fetching=false;}
  }
  desk.poll=poll;
  poll(refresh);
}
function setupFilters(){
  const sections=desk.data.sections||[],rows=sections.flatMap(s=>s.rows||[]);
  const fields=[['panel-sport',r=>r.Sport,'All sports'],['panel-book',r=>r.Book||r['Line from'],'All sportsbooks'],['panel-market',r=>r.Stat||r.Statistic||r.Market,'All statistics'],['panel-result',r=>r.Status,'All outcomes'],['panel-strategy',r=>r.Strategy,'All strategies'],['panel-replay',r=>r.Replayed,'All entries']];
  for(const [id,get,label]of fields){const select=$(id);select.replaceChildren(new Option(label,''));[...new Set(rows.map(get).filter(v=>v!=null&&v!==''&&v!=='-'))].sort().forEach(v=>select.append(new Option(id==='panel-replay'?(v==='Yes'?'Replayed':'Forward / manual'):ViewCards.friendly(v),v)));select.parentElement.hidden=select.options.length===1;}
  $('panel-tools').hidden=desk.key==='parlay'||(!rows.length&&sections.length<2);$('panel-search').parentElement.hidden=!rows.length;
  $('panel-history-label').hidden=!['board','longshots'].includes(desk.key);
  $('panel-section-label').hidden=sections.length<2;$('panel-section').replaceChildren(new Option('All sections',''));
  sections.forEach((section,index)=>$('panel-section').append(new Option(`${section.title}${section.rows?.length?' ('+section.rows.length+')':''}`,String(index))));
  if(sections.length>1){const first=desk.key==='predictions'&&sections[1]?.rows?.length?1:sections.findIndex(s=>s.rows?.length);$('panel-section').value=String(Math.max(0,first));}
  if(desk.key==='models')$('panel-section').value='';
  $('panel-filter-details').hidden=!rows.length||(fields.every(([id])=>$(id).parentElement.hidden)&&$('panel-history-label').hidden);
}
function filteredRows(rows){const search=$('panel-search').value.trim().toLowerCase();
  return rows.filter(r=>{
    for(const [id,v]of [['panel-sport',r.Sport],['panel-book',r.Book||r['Line from']],['panel-market',r.Stat||r.Statistic||r.Market],['panel-result',r.Status],['panel-strategy',r.Strategy],['panel-replay',r.Replayed]])if($(id).value&&String(v)!==$(id).value)return false;
    if('_current'in r&&!$('panel-history').checked&&(!r._current||Date.parse(r._expires_at)<=Date.now()))return false;
    return !search||Object.entries(r).some(([k,v])=>!k.startsWith('_')&&display(v).toLowerCase().includes(search));
  });
}
function appendMetrics(parent,metrics){if(!metrics?.length)return;const row=el('div',undefined,'summary-metrics');metrics.forEach(m=>{const box=el('div',undefined,'panel');box.append(el('span',m.label,'muted small'),el('strong',display(m.value)));row.append(box);});parent.append(row);}
function actionLink(parent,text,url){const href=safeLink(url);if(!href)return;const a=el('a',text,'text-button');a.href=href;a.target='_blank';a.rel='noopener noreferrer';parent.append(a);}
function rowActions(parent,row){
  actionLink(parent,row._second_link?'Open over':'Open sportsbook',row._link);actionLink(parent,'Open under',row._second_link);
  if(row._bet_id){const review=el('button','Review & check price','text-button');review.addEventListener('click',async()=>{try{const offer=await api('/offers/'+row._bet_id);state.online=true;openOffer(offer);}catch(e){message(e.message);}});parent.append(review);}
  if(row._opportunity_id&&row._current&&Date.parse(row._expires_at)>Date.now()){
    const details=el('details',undefined,'paper-save');details.append(el('summary','Save a paper entry'));
    const form=el('form'),label=el('label','Hypothetical stake ($)'),input=el('input');input.type='number';input.min='.01';input.max='10000';input.step='.01';input.value='1';input.required=true;label.append(input);
    const button=el('button','Save paper entry','secondary');button.type='submit';form.append(label,button);form.addEventListener('submit',async e=>{e.preventDefault();button.disabled=true;try{const out=await api('/paper-entries',{method:'POST',body:JSON.stringify({opportunity_id:row._opportunity_id,stake:Number(input.value)})});message(out.created?'Simulated entry saved in Paper Bets.':'This simulated entry was already saved.');}catch(error){message(error.message);}finally{button.disabled=false;}});details.append(form);parent.append(details);
  }
}
function renderRows(parent,section,index){
  const rows=filteredRows(section.rows||[]),limit=desk.limits[index]||25;
  parent.replaceChildren();
  if(section.note){if(String(section.note).length>240){const note=el('details',undefined,'view-guide');note.append(el('summary',desk.key==='nfl-report'?'Matchup notes':'Context & assumptions'),el('p',display(section.note),'panel-note'));parent.append(note);}else parent.append(el('p',display(section.note),'panel-note'));}
  if(section.source_at)parent.append(el('p',`Report updated ${when(section.source_at)}${Date.now()-Date.parse(section.source_at)>86400000?' · more than a day old':''}`,'muted small'));
  if(section.source_status)parent.append(el('p','Report status: '+section.source_status,'muted small'));
  if(!(section.rows||[]).length){if(!section.note)parent.append(el('p','No saved records here yet. Try another section or refresh after the next run.','empty'));return;}
  parent.append(el('p',`${rows.length} matching records · ${Math.min(limit,rows.length)} shown`,'muted small'));
  if(!rows.length){const empty=el('div',undefined,'empty');empty.append(el('h3','No matching records'),el('p','Try another filter or clear your search.'));const clear=el('button','Reset filters','secondary');clear.type='button';clear.addEventListener('click',resetFilters);empty.append(clear);parent.append(empty);return;}
  const grid=el('div',undefined,'record-grid');for(const row of rows.slice(0,limit))grid.append(ViewCards.card(row,section,desk.key));parent.append(grid);
  if(rows.length>limit){const more=el('button',`Show 25 more (${rows.length} records)`,'secondary');more.addEventListener('click',()=>{desk.limits[index]=limit+25;renderRows(parent,section,index);});parent.append(more);}
}
function renderPanel(){
  const root=$('panel-content');root.dataset.view=desk.key;root.replaceChildren();if(!desk.data)return;
  const chips=$('panel-active-filters');chips.replaceChildren();
  for(const id of [...filterIds.filter(id=>id!=='panel-section'),'panel-history']){const input=$(id),active=id==='panel-history'?input.checked:input.value;if(!active)continue;const text=id==='panel-history'?'Expired quotes':input.tagName==='SELECT'?input.selectedOptions[0].text:'Search: '+input.value;const chip=el('button',text+' ×','filter-chip');chip.type='button';chip.setAttribute('aria-label','Remove filter: '+text);chip.addEventListener('click',()=>{if(id==='panel-history')input.checked=false;else input.value='';desk.limits={};rememberFilters();renderPanel();});chips.append(chip);}chips.hidden=!chips.children.length;
  if(desk.data.notice)root.append(el('p',desk.data.notice,'notice'));appendMetrics(root,desk.data.metrics);
  if(desk.key==='parlay'){renderParlay(root);return;}
  if(desk.key==='today'){renderToday(root,desk.data);return;}
  ViewCards.guide(root,desk.key);ViewCards.overview(root,desk.key,desk.data.sections||[]);
  if(desk.key==='shortlist')renderShortlistChecks(root);
  const selected=$('panel-section').value;
  (desk.data.sections||[]).forEach((section,index)=>{if(selected!==''&&selected!==String(index))return;const details=el('details',undefined,'report-section');details.open=selected!==''||index===0||(desk.key==='models'&&index===1);const summary=el('summary');summary.append(el('span',section.title));if(section.rows?.length)summary.append(el('span',String(filteredRows(section.rows).length),'section-count'));details.append(summary);const content=el('div',undefined,'report-body');details.append(content);let rendered=false;function fill(){if(!rendered&&details.open){renderRows(content,section,index);rendered=true;}}details.addEventListener('toggle',fill);root.append(details);fill();});
}
function resetFilters(){for(const id of filterIds)if(id!=='panel-section')$(id).value='';$('panel-history').checked=false;desk.limits={};rememberFilters();renderPanel();}
function renderParlay(root){
  ParlayLab.render(root,desk.data);
}
function renderShortlistChecks(root){
  const active=desk.data.active_checks||[];if(!active.length){root.append(el('p','No frozen shortlist offers are currently inside the five-minute account-check window.','muted'));return;}
  for(const row of active){const card=el('div',undefined,'panel');card.append(el('h3',`S${row.decision_id} · ${row.player} ${row.side} ${row.line}`),el('p',`${row.event} · ${row.market} · captured ${when(row.captured_at)}`));actionLink(card,'Open FanDuel',row.link);
    const form=el('form'),statusLabel=el('label','What is available in your account?'),status=el('select');for(const [v,t]of [['available','Available'],['disappeared','Disappeared'],['suspended','Suspended'],['changed_line','Changed line']])status.append(new Option(t,v));statusLabel.append(status);
    const lineLabel=el('label','Displayed line'),line=el('input');line.type='number';line.step='any';line.value=row.line;lineLabel.append(line);
    const oddsLabel=el('label','Displayed American odds'),price=el('input');price.type='number';price.placeholder='-110 or +105';oddsLabel.append(price);
    const confirmLabel=el('label',undefined,'check-label'),confirm=el('input');confirm.type='checkbox';confirm.required=true;confirmLabel.append(confirm,document.createTextNode('I checked this in my FanDuel account just now'));
    const button=el('button','Save account price check','primary');button.type='submit';form.append(statusLabel,lineLabel,oddsLabel,confirmLabel,button);form.addEventListener('submit',async e=>{e.preventDefault();button.disabled=true;try{await api('/shortlist-checks',{method:'POST',body:JSON.stringify({decision_id:row.decision_id,side:row.side,outcome:status.value,line:line.value===''?null:Number(line.value),price:price.value===''?null:Number(price.value),personally_checked_now:confirm.checked})});message('Account check saved in the frozen trial.');}catch(error){message(error.message);}finally{button.disabled=false;}});card.append(form);root.append(card);}
}
$('nav-explore').addEventListener('click',explore);$('all-views').addEventListener('click',explore);
$('open-today').addEventListener('click',()=>openTab('today').catch(e=>message(e.message)));
$('nav-predictions').addEventListener('click',()=>openTab('predictions').catch(e=>message(e.message)));
$('nav-paper').addEventListener('click',()=>openTab('paper').catch(e=>message(e.message)));
$('panel-refresh').addEventListener('click',()=>openTab(desk.key,true).catch(e=>message(e.message)));
for(const id of [...filterIds,'panel-history'])$(id).addEventListener(id==='panel-search'?'input':'change',()=>{desk.limits={};rememberFilters();renderPanel();});
$('panel-reset').addEventListener('click',resetFilters);
$('panel-export').addEventListener('click',()=>{if(!desk.data)return;const blob=new Blob([JSON.stringify(desk.data,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=el('a');a.href=url;a.download=`supernova-${desk.key}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
document.addEventListener('visibilitychange',()=>{if(document.hidden){clearTimeout(desk.timer);return;}if(state.area==='research'){if(desk.data&&['board','longshots'].includes(desk.key))renderPanel();desk.poll?.();}});
window.addEventListener('online',()=>{if(state.area==='research')desk.poll?.();});
setInterval(()=>{if(state.area!=='research')return;for(const card of document.querySelectorAll('.record-card[data-expires]'))if(Date.parse(card.dataset.expires)<=Date.now()){const status=card.querySelector('.quote-state');if(status)status.textContent='Expired quote';for(const button of card.querySelectorAll('.paper-save button,.record-actions>.primary'))button.disabled=true;}},5000);
