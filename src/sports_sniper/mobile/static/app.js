'use strict';
const $ = id => document.getElementById(id);
const state = {offers:[], me:null, view:'current', area:'offers', online:false, selected:null, requestId:null, opening:false, loading:null, offerLimit:25, liveKey:''};
const sportNames = {nba:'NBA',nfl:'NFL',ncaaf:'NCAA football',mlb:'MLB'};
const bookNames = {fanduel:'FanDuel',draftkings:'DraftKings',espnbet:'ESPN BET',betmgm:'BetMGM',fanatics:'Fanatics'};
function el(tag, text, cls) { const n=document.createElement(tag); if(text!==undefined)n.textContent=text; if(cls)n.className=cls; return n; }
function odds(v) { return v==null?'—':`${v>0?'+':''}${v}`; }
function percent(v) { return v==null?'—':`${(v*100).toFixed(1)}%`; }
function when(v) { return v?new Date(v).toLocaleString([], {month:'short',day:'numeric',hour:'numeric',minute:'2-digit'}):'Unknown'; }
function quoteAge(v){const seconds=(Date.now()-Date.parse(v))/1000;return !Number.isFinite(seconds)||seconds<0?'Unknown':seconds<60?`${Math.floor(seconds)}s old`:seconds<3600?`${Math.floor(seconds/60)}m old`:`${Math.floor(seconds/3600)}h old`;}
function quoteClock(v){const node=el('span',quoteAge(v));if(v)node.dataset.quoteTime=v;return node;}
function current(o) { return o.current && Date.parse(o.expires_at)>Date.now(); }
function message(text) { $('message').textContent=text; $('message').hidden=false; clearTimeout(message.timer); message.timer=setTimeout(()=>$('message').hidden=true,7000); }
async function api(path, options={}) {
  const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),15000);
  let response,result;
  try{response=await fetch('/api'+path,{credentials:'same-origin',cache:'no-store',...options,signal:controller.signal,headers:{'Content-Type':'application/json',...options.headers}});result=await response.json();}finally{clearTimeout(timer);}
  if(!response.ok){if(response.status===401)showLogin();const detail=typeof result.detail==='string'?result.detail:'Please check the entered values.';const error=new Error(detail);error.status=response.status;throw error;}
  return result;
}
function choice(parent,value,label,checked){const item=el('label',undefined,'check-label');const input=el('input');input.type='checkbox';input.value=value;input.checked=checked;item.append(input,document.createTextNode(label));parent.append(item);}
function renderSettings() {
  const me=state.me, p=me.preferences;
  renderTestStatus();
  $('full-dashboard').href=me.dashboard_url;
  $('sport-options').replaceChildren();Object.entries(sportNames).forEach(([v,n])=>choice($('sport-options'),v,n,p.sports.includes(v)));
  $('book-options').replaceChildren();me.books.forEach(v=>choice($('book-options'),v,bookNames[v]||v,p.books.includes(v)));
  $('quiet-enabled').checked=p.quiet_enabled;$('quiet-start').value=p.quiet_start;$('quiet-end').value=p.quiet_end;$('timezone').value=p.timezone;
  const standalone=window.matchMedia('(display-mode: standalone)').matches||window.navigator.standalone;
  const iphone=/iphone|ipad|ipod/i.test(navigator.userAgent);
  const supported='serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window && window.isSecureContext;
  $('install').hidden=!iphone||standalone;
  $('enable-push').disabled=!supported||iphone&&!standalone;
  $('enable-push').hidden=me.notifications;
  $('test-push').hidden=$('disable-push').hidden=!me.notifications;
  $('notification-state').textContent=me.notifications?'Notifications enabled for this device.':iphone&&!standalone?'Add this app to your Home Screen and open it there to enable notifications.':!supported?'This browser needs a secure connection and Web Push support. Open the private HTTPS address on your phone.':'Get a notification when a new paper opportunity meets the existing alert rules.';
  $('worker-state').textContent=me.notification_worker.enabled?`Delivery worker: ${me.notification_worker.last_pass_at?'last pass '+when(me.notification_worker.last_pass_at):'starting'}.`:'Preview mode: background delivery is off.';
  $('delivery-list').replaceChildren();
  if(!me.deliveries.length)$('delivery-list').append(el('p','No delivery attempts for this device yet. New alerts start after notifications are enabled.','muted small'));
  me.deliveries.forEach(d=>{const item=el('div',undefined,'delivery');item.append(el('strong',`Paper #${d.bet_id} · ${d.state}`),el('div',`${d.attempts} attempt${d.attempts===1?'':'s'} · accepted ${when(d.accepted_at)}`),el('div',`Received ${when(d.received_at)} · opened ${when(d.opened_at)}`));if(d.error)item.append(el('div',d.error));$('delivery-list').append(item);});
}
function renderTestStatus() {
  const test=state.me?.latest_test, status=$('test-status');
  status.hidden=!test;if(!test)return;
  const prefix=`Last test · ${when(test.created_at)}. `;
  status.textContent=prefix+(test.opened_at?'You opened the test notification.':test.received_at?'Your phone acknowledged receiving the test.':test.state==='failed'?`Sending failed (${test.error}). This failure is saved for diagnosis.`:test.state==='sending'?'Sending to the push service…':'The push service accepted it; your phone has not acknowledged it yet. Keep Tailscale connected. If no banner appears, check this app’s notification settings and Focus on your phone.');
}
async function refreshTestStatus() {
  try{state.me=await api('/me');renderTestStatus();}catch(e){/* Keep the last known test result during a connection loss. */}
}
function renderOffers(){
  state.liveKey=state.offers.filter(current).map(o=>o.id).join(',');
  const live=state.offers.filter(current);$('current-count').textContent=live.length;
  const filtered=state.offers.filter(o=>(state.view==='recent'||current(o))&&(!$('sport-filter').value||o.sport===$('sport-filter').value)&&(!$('book-filter').value||o.book===$('book-filter').value));
  $('offers').replaceChildren();
  if(!filtered.length){const empty=el('div',undefined,'empty');empty.append(el('span','✦','empty-mark'),el('h2',state.view==='current'?'No current price checks.':'No saved picks in this view.'),el('p',state.view==='current'?'We’ll surface the next qualifying paper opportunity when the scanner saves it. A quiet screen is a valid result.':'Recent paper selections appear here for 36 hours. Try a different sport or sportsbook.'));$('offers').append(empty);return;}
  filtered.slice(0,state.offerLimit).forEach(o=>{const card=el('article',undefined,'card');const top=el('div',undefined,'card-top');top.append(el('span',sportNames[o.sport]||o.sport,'sport'),el('span',current(o)?'Current paper offer':'Expired / history',`quote-state${current(o)?'':' expired'}`));card.append(top,el('h2',o.title),el('p',o.game,'game'));const price=el('div',undefined,'price-row');price.append(el('span',o.book_name,'book'),el('span',odds(o.price),'price'));card.append(price,metrics(o));const actions=el('div',undefined,'offer-actions');if(current(o)&&o.parlay_identity)ViewCards.addToSlip(actions,o.parlay_identity);const button=el('button','Review & check price',actions.children.length?'secondary':'primary');button.addEventListener('click',()=>openOffer(o));actions.append(button);card.append(actions,el('p',`Seen ${when(o.observed_at)} · starts ${when(o.starts_at)}`,'muted small'));$('offers').append(card);});
  if(filtered.length>state.offerLimit){const more=el('button',`Show 25 more (${filtered.length} saved picks)`,'secondary');more.addEventListener('click',()=>{state.offerLimit+=25;renderOffers();});$('offers').append(more);}
}
function metrics(o){const row=el('div',undefined,'metrics pick-evidence');[['Sportsbook odds',odds(o.price)],['Model prediction',o.model_prediction==null?'—':Number(o.model_prediction).toFixed(1)],['Model chance',percent(o.model_probability)],['Market chance',percent(o.probability)],['Quote age',null],['Estimated EV',percent(o.ev)]].forEach(([label,value])=>{const box=el('div'),strong=el('strong',value===null?undefined:value);if(label==='Quote age')strong.append(quoteClock(o.quote_updated_at));box.append(el('span',label),strong);row.append(box);});if(o.model_prediction==null||o.model_probability==null){const note=el('p',o.model_prediction_note||'No matching model forecast was saved. Missing values are not zero.','muted small');note.classList.add('evidence-note');row.append(note);}return row;}
function localInput(date){const d=new Date(date);return new Date(d.getTime()-d.getTimezoneOffset()*60000).toISOString().slice(0,19);}
function openOffer(o){
  state.selected=o;state.requestId=crypto.randomUUID();$('offer-detail').replaceChildren();
  $('offer-detail').append(el('h2',o.title),el('p',o.game),el('div',`${o.book_name} ${odds(o.price)}`,'price'),el('p',current(o)?`Saved quote expires ${when(o.expires_at)}.`:`${o.status}. This price may be gone.`,'quote-state'),metrics(o),el('p',`Observed ${when(o.observed_at)} · sportsbook updated ${when(o.quote_updated_at)}`));
  if(o.explanation)$('offer-detail').append(el('p',o.explanation));
  if(o.model_version)$('offer-detail').append(el('p',`Model: ${o.model_version}. Its probability is a research comparison.`));
  if(o.link){const a=el('a',`Open ${o.book_name}`,'primary');a.href=o.link;a.target='_blank';a.rel='noopener noreferrer';$('offer-detail').append(a);}
  else $('offer-detail').append(el('p','No exact sportsbook link was saved. Find this player, market and line in your account.'));
  $('check-outcome').value='available';$('check-line').value=o.line??'';$('check-price').value=o.price;$('check-time').value=localInput(new Date());$('check-message').textContent='';$('check-price-fields').hidden=false;$('save-check').disabled=!state.online;
  $('offer-dialog').showModal();
}
async function load(){if(state.loading)return state.loading;state.loading=loadOffers().finally(()=>state.loading=null);return state.loading;}
async function loadOffers(){
  try{const data=await api('/offers');state.offers=data.offers;state.online=true;$('offline').hidden=true;
    const age=data.last_scan_at?(Date.now()-Date.parse(data.last_scan_at))/60000:null;
    $('scan-state').textContent=age==null?'No scans saved yet':`${age>15?'Collection may be stale · ':'Last scan · '}${when(data.last_scan_at)}`;
    renderOffers();if($('offer-dialog').open)$('save-check').disabled=false;
    const id=new URLSearchParams(location.search).get('bet');
    if(id&&!state.opening){state.opening=true;const o=state.offers.find(x=>x.id===Number(id))||await api('/offers/'+encodeURIComponent(id));openOffer(o);history.replaceState(null,'','/');}
  }catch(e){state.online=false;$('offline').hidden=false;$('save-check').disabled=true;if(e.status===401)showLogin();else if(state.opening)message(e.message);}
}
function showLogin(){state.me=null;state.offers=[];state.online=false;state.selected=null;if($('offer-dialog').open)$('offer-dialog').close();document.dispatchEvent(new Event('session-ended'));$('startup').hidden=true;$('connect').hidden=false;$('workspace').hidden=$('navigation').hidden=true;}
function showArea(area, heading, description, nav=area){
  state.area=area;
  for(const key of ['offers','settings','explore','research'])$(key+'-panel').hidden=key!==area;
  for(const button of $('navigation').querySelectorAll('button')){const active=button.id==='nav-'+nav;button.classList.toggle('active',active);if(active)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');}
  $('page-title').textContent=heading;$('page-description').textContent=description;
}
async function start(){
  try{state.me=await api('/me');$('startup').hidden=true;$('connect').hidden=true;$('workspace').hidden=$('navigation').hidden=false;
    $('book-filter').replaceChildren(new Option('All sportsbooks',''));state.me.books.forEach(v=>$('book-filter').append(new Option(bookNames[v]||v,v)));
    renderSettings();await load();
    document.dispatchEvent(new Event('session-started'));
    if('serviceWorker' in navigator)await navigator.serviceWorker.register('/sw.js');
  }catch(e){if(e.status===401)showLogin();else{$('startup').textContent='Could not reach your private server. Check Tailscale and reload this page.';message('Could not connect to the app. Check Tailscale and try again.');}}
}
$('login-form').addEventListener('submit',async e=>{e.preventDefault();const button=e.target.querySelector('button');button.disabled=true;try{await api('/login',{method:'POST',body:JSON.stringify({code:$('pair-code').value})});$('pair-code').value='';await start();}catch(error){message(error.message);}finally{button.disabled=false;}});
for(const view of ['current','recent'])$(view+'-tab').addEventListener('click',()=>{state.view=view;state.offerLimit=25;$('current-tab').classList.toggle('selected',view==='current');$('recent-tab').classList.toggle('selected',view==='recent');renderOffers();});
for(const id of ['sport-filter','book-filter'])$(id).addEventListener('change',()=>{state.offerLimit=25;renderOffers();});$('refresh').addEventListener('click',load);
$('nav-offers').addEventListener('click',()=>{showArea('offers','Your next price check.','Saved picks. Exact prices. Evidence you can verify.');load();});
$('nav-settings').addEventListener('click',async()=>{showArea('settings','Make alerts useful.','Your device, sportsbooks and notification preferences.');try{state.me=await api('/me');renderSettings();}catch(e){message(e.message);}});
$('close-dialog').addEventListener('click',()=>$('offer-dialog').close());
$('check-outcome').addEventListener('change',()=>{$('check-price-fields').hidden=['gone','suspended'].includes($('check-outcome').value);});
$('check-form').addEventListener('submit',async e=>{e.preventDefault();$('save-check').disabled=true;try{const body={request_id:state.requestId,bet_id:state.selected.id,outcome:$('check-outcome').value,checked_at:new Date($('check-time').value).toISOString(),displayed_line:$('check-line').value===''?null:Number($('check-line').value),displayed_price:$('check-price').value===''?null:Number($('check-price').value)};await api('/checks',{method:'POST',body:JSON.stringify(body)});$('offer-dialog').close();message('Price check saved. No wager was recorded.');}catch(error){$('check-message').textContent=error.message;}finally{$('save-check').disabled=!state.online;}});
$('preferences-form').addEventListener('submit',async e=>{e.preventDefault();const selected=id=>[...$(id).querySelectorAll('input:checked')].map(n=>n.value);try{await api('/preferences',{method:'PUT',body:JSON.stringify({sports:selected('sport-options'),books:selected('book-options'),quiet_enabled:$('quiet-enabled').checked,quiet_start:$('quiet-start').value,quiet_end:$('quiet-end').value,timezone:$('timezone').value})});state.me=await api('/me');message('Notification preferences saved.');}catch(error){message(error.message);}});
function publicKey(s){const data=atob(s.replace(/-/g,'+').replace(/_/g,'/')+'='.repeat((4-s.length%4)%4));return Uint8Array.from(data,c=>c.charCodeAt(0));}
$('enable-push').addEventListener('click',async()=>{const button=$('enable-push');button.disabled=true;try{const permission=await Notification.requestPermission();if(permission!=='granted')throw new Error('Notifications were not allowed. You can change this in your device settings.');const registration=await navigator.serviceWorker.ready;const previous=await registration.pushManager.getSubscription();if(previous)await previous.unsubscribe();const subscription=await registration.pushManager.subscribe({userVisibleOnly:true,applicationServerKey:publicKey(state.me.vapid_public_key)});await api('/subscription',{method:'POST',body:JSON.stringify(subscription.toJSON())});state.me=await api('/me');renderSettings();message('Notifications enabled. New qualifying offers will appear here.');}catch(e){message(e.message);button.disabled=false;}});
$('disable-push').addEventListener('click',async()=>{try{await api('/subscription',{method:'DELETE'});const reg=await navigator.serviceWorker.ready;const subscription=await reg.pushManager.getSubscription();if(subscription)await subscription.unsubscribe();state.me=await api('/me');renderSettings();}catch(e){message(e.message);}});
$('test-push').addEventListener('click',async()=>{const button=$('test-push');button.disabled=true;try{const result=await api('/test-notification',{method:'POST'});message(result.note);}catch(e){message(e.message);}finally{await refreshTestStatus();renderSettings();button.disabled=false;}});
window.addEventListener('online',load);document.addEventListener('visibilitychange',()=>{if(!document.hidden&&state.me)load();});
setInterval(()=>{if(!document.hidden&&state.me&&state.area==='offers')load();},20000);setInterval(()=>{if(state.me&&state.area==='offers'&&!$('offer-dialog').open&&state.liveKey!==state.offers.filter(current).map(o=>o.id).join(','))renderOffers();},10000);
setInterval(()=>{const test=state.me?.latest_test;if(!document.hidden&&!$('settings-panel').hidden&&test&&!test.received_at&&!test.opened_at&&test.state!=='failed'&&Date.now()-Date.parse(test.created_at)<180000)refreshTestStatus();},3000);
setInterval(()=>{if(!document.hidden)document.querySelectorAll('[data-quote-time]').forEach(node=>{node.textContent=quoteAge(node.dataset.quoteTime);});},5000);
start();
