'use strict';
// A shared status survives tab changes. Only this explicit POST spends credits.
const OddsRefresh=(()=>{
  let timer=null, data=null, seen=null, sending=false, polling=false, session=0;
  function schedule(delay){clearTimeout(timer);if(state.me&&!document.hidden)timer=setTimeout(poll,delay);}
  async function refreshViews(){
    desk.cache.clear();await load();
    if(state.area==='research'&&desk.poll){rememberFilters();await desk.poll(true);}
  }
  function render(){
    if(!data)return;
    const job=data.job,running=job?.status==='running',cooldown=data.cooldown_seconds||0;
    $('odds-refresh-start').disabled=sending||running||cooldown>0||!navigator.onLine;
    $('odds-refresh-start').textContent=running?'Refreshing…':cooldown?`Ready in ${cooldown}s`:'Refresh odds';
    $('odds-refresh-scope').textContent=`${data.scope} Up to ${data.max_credits} credits per refresh; stops before the ${data.credit_floor}-credit reserve.`;
    let text=job?`${running?'In progress':job.status==='complete'?'Finished':job.status==='partial'?'Partly refreshed':job.status==='blocked'?'Paused':job.status==='interrupted'?'Interrupted':'Failed'} · ${when(job.finished_at||job.started_at)}. ${job.message||''}`:`Ready. A refresh uses up to ${data.max_credits} API credits.`;
    if(job?.planned_requests!=null)text+=` ${job.completed_requests||0}/${job.planned_requests} requests completed.`;
    if(job?.returned_quote_sides!=null)text+=` ${job.returned_quote_sides} quote sides returned (freshness checked separately).`;
    if(job?.empty_responses)text+=` ${job.empty_responses} empty responses.`;
    if(job?.credits_used!=null)text+=` ${job.credits_used} credits confirmed used; ${job.credits_remaining??'unknown'} remaining.`;
    if(job?.warnings?.length)text+=' '+job.warnings.join(' ');
    if(job?.errors?.length)text+=' '+job.errors.join(' ');
    $('odds-refresh-status').textContent=text;
  }
  async function apply(value){
    data=value;render();const job=data.job;
    if(job&&job.status!=='running'&&seen!==job.id){seen=job.id;await refreshViews();}
    schedule(job?.status==='running'?1500:data.cooldown_seconds?5000:30000);
  }
  async function poll(){
    if(!state.me||document.hidden||polling){schedule(2000);return;}
    polling=true;const current=session;
    try{const value=await api('/odds-refresh');if(current===session&&state.me)await apply(value);}
    catch(error){if(current===session&&state.me){$('odds-refresh-status').textContent='Refresh status unavailable. Reconnect to check; no automatic request was started.';$('odds-refresh-start').disabled=true;schedule(5000);}}
    finally{polling=false;}
  }
  $('odds-refresh-start').addEventListener('click',async()=>{
    if(sending||data?.job?.status==='running'||data?.cooldown_seconds)return;
    sending=true;render();const current=session;
    try{const sport=$('odds-refresh-sport').value;const value=await api('/odds-refresh',{method:'POST',body:JSON.stringify({sports:sport?[sport]:data.sports})});if(current===session&&state.me)await apply(value);}
    catch(error){$('odds-refresh-status').textContent='Could not confirm the refresh request. Checking its status before retrying…';schedule(1000);}
    finally{sending=false;render();}
  });
  document.addEventListener('session-ended',()=>{session++;clearTimeout(timer);data=null;seen=null;$('odds-refresh-start').disabled=true;});
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)poll();else clearTimeout(timer);});
  window.addEventListener('online',poll);
  // Pairing may still be in progress when deferred scripts finish loading.
  schedule(1000);const startup=setInterval(()=>{if(state.me){clearInterval(startup);poll();}},1000);
  document.addEventListener('session-started',poll);
  return {poll};
})();
