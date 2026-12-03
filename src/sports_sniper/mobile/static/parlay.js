'use strict';
// A draft slip is local to this tab. It never creates a wager or a paper ledger row.
const ParlayLab=(()=>{
  const storageKey='supernova-parlay-slip-v1';
  let draft=[];
  let browseSeed=null;
  const view={filters:{},limit:24,slipOpen:null,extraOpen:null,price:''};
  try{const saved=JSON.parse(sessionStorage.getItem(storageKey)||'[]');if(Array.isArray(saved))draft=saved.slice(0,12).filter(r=>r&&typeof r.key==='string');}catch{}
  const key=l=>JSON.stringify([l.book,l.sport,l.event_id,l.player_key,l.market,l.line,l.side]);
  const group=l=>JSON.stringify([l.sport,l.event_id,l.player_key,l.market.replace(/_alternate$/,'')]);
  const selection=l=>l.selection_label||`${l.side?.[0]?.toUpperCase()||''}${l.side?.slice(1)||''}${l.line==null?'':' '+l.line}`;
  const persist=()=>{try{sessionStorage.setItem(storageKey,JSON.stringify(draft));}catch{}};
  const clear=()=>{draft=[];view.price='';try{sessionStorage.removeItem(storageKey);}catch{}};
  document.addEventListener('session-ended',()=>{clear();view.filters={};view.limit=24;view.slipOpen=view.extraOpen=null;});
  function render(root,data){
    const legs=data.legs||[],byKey=new Map(legs.map(l=>[key(l),l]));
    let changed=false;
    draft=draft.map(old=>{const live=byKey.get(old.key);if(!live){changed=true;return {...old,missing:true};}if(old.price!==live.price)changed=true;return {...live,key:old.key,missing:false};});persist();
    if(changed)view.price='';
    const layout=el('div',undefined,'parlay-layout'),browse=el('section',undefined,'parlay-browse');
    const intro=el('div',undefined,'lab-intro');intro.append(el('h2',"Today's player props"),el('p','Browse saved props from FanDuel, DraftKings and your other sportsbooks. Current prices can be added to a slip; older prices stay visible for comparison.','muted'));
    if(data.slate_date)intro.append(el('p',`${data.slate_date} · day defined in Denver time`,'muted small'));
    if(data.coverage_note)intro.append(el('p',data.coverage_note,'muted small'));
    browse.append(intro);
    const filters=el('div',undefined,'lab-filters');
    function select(label,id,options){const wrap=el('label',label),input=el('select');input.id=id;input.setAttribute('aria-label',label);for(const [value,text]of options)input.append(new Option(text,value));wrap.append(input);filters.append(wrap);return input;}
    const books=[...new Set(['fanduel','draftkings',...(data.books||[]),...[...legs,...draft].map(l=>l.book)])];
    const book=select('Sportsbook','lab-book',[['','All sportsbooks'],...books.map(b=>[b,`${bookNames[b]||b} (${legs.filter(l=>l.book===b).length})`])]);
    const freshness=select('Prices to show','lab-freshness',[['','All saved props today'],['current','Current prices only'],['old','Needs a fresh price']]);
    const games=new Map(legs.map(l=>[l.event_id,l.event_name]));
    const game=select('Game','lab-game',[['','All games'],...games]);
    const markets=new Map(legs.map(l=>[l.market,l.market_label||l.market.replace(/^player_/,'').replaceAll('_',' ')]));
    const market=select('Statistic','lab-market',[['','All statistics'],...markets]);
    const side=select('Side','lab-side',[['','All sides'],['over','Over'],['under','Under'],['yes','Yes'],['no','No']]);
    const sport=select('Sport','lab-sport',[['','All sports'],...[...new Set(legs.map(l=>l.sport))].map(s=>[s,s.toUpperCase()])]);
    const searchWrap=el('label','Search players', 'lab-search'),search=el('input');search.type='search';search.placeholder='Player or team';search.id='lab-search';searchWrap.append(search);filters.append(searchWrap);browse.append(filters);
    for(const input of [book,game,market,side,sport,freshness,search]){const saved=view.filters[input.id];if(saved!==undefined){if(input.tagName==='SELECT'&&saved&&![...input.options].some(o=>o.value===saved))input.append(new Option('Previously selected (unavailable)',saved));input.value=saved;}input.addEventListener(input===search?'input':'change',()=>{view.filters[input.id]=input.value;view.limit=24;});}
    if(browseSeed){search.value=browseSeed.player||'';if(books.includes(browseSeed.book))book.value=browseSeed.book;browseSeed=null;}
    for(const input of [book,game,market,side,sport,freshness,search])view.filters[input.id]=input.value;
    const extra=el('details',undefined,'lab-extra'),extraGrid=el('div',undefined,'lab-extra-grid');
    extra.open=view.extraOpen??matchMedia('(min-width:900px)').matches;extra.addEventListener('toggle',()=>{if(extra.isConnected)view.extraOpen=extra.open;});extra.append(el('summary','Filter by game, statistic or side'),extraGrid);
    for(const input of [sport,game,market,side])extraGrid.append(input.parentElement);filters.append(extra);
    const count=el('p','','muted small'),cards=el('div',undefined,'lab-cards'),more=el('button','Show 24 more','secondary');more.type='button';
    const reset=el('button','Reset filters','text-button');reset.type='button';filters.append(reset);count.hidden=!legs.length;
    let limit=view.limit;const notice=el('p','','notice');notice.hidden=true;notice.setAttribute('role','status');
    browse.append(count,notice,cards,more);
    if(data.model_sources_unavailable?.length)browse.append(el('p',`Saved forecasts are temporarily unavailable for ${data.model_sources_unavailable.join(', ')}. Missing model values stay blank.`, 'muted small'));
    const slip=el('details',undefined,'parlay-slip');slip.id='parlay-slip';slip.open=view.slipOpen??matchMedia('(min-width:900px)').matches;slip.addEventListener('toggle',()=>{if(slip.isConnected)view.slipOpen=slip.open;});
    const summary=el('summary'),body=el('div',undefined,'slip-body');slip.append(summary,body);layout.append(browse,slip);root.append(layout);
    let epoch=0,handoff=null,priceValue=view.price,resultNode;
    const say=text=>{notice.textContent=text;notice.hidden=!text;};
    const current=l=>!l.missing&&l.current!==false&&byKey.has(l.key||key(l))&&Date.parse(l.expires_at)>Date.now();
    const canCalculate=()=>draft.length>=2&&draft.every(l=>current(l)&&l.calculation_supported!==false)&&data.correlations_available&&
      (draft.every(l=>l.probability!=null&&l.probability>0&&l.probability<1)||draft.every(l=>l.model_probability!=null&&l.model_probability>0&&l.model_probability<1));
    const payload=()=>({generation:data.generated_at,legs:draft.map(l=>byKey.get(l.key)?.id)});
    function metrics(parent,l){
      const row=el('dl',undefined,'leg-metrics');
      for(const [label,value]of [['Odds',odds(l.price)],['Prediction',l.model_prediction==null?'—':Number(l.model_prediction).toFixed(1)],['Model chance',l.model_probability==null?'—':percent(l.model_probability)],['Market chance',percent(l.probability)]]){
        const cell=el('div');cell.append(el('dt',label),el('dd',value));row.append(cell);
      }const age=el('div'),value=el('dd');value.append(quoteClock(l.updated_at));age.append(el('dt','Quote age'),value);row.append(age);parent.append(row);
      if(l.model_probability==null||l.model_prediction==null)parent.append(el('p',data.enrichment_pending?'Loading saved model evidence…':'No matching forecast or exact-line model probability is available. Missing values are not zero.','muted small'));
    }
    function choose(l){
      if(!current(l)&&!draft.some(r=>r.key===key(l))){say('This saved price expired. Wait for a current quote.');return;}
      const k=key(l),index=draft.findIndex(r=>r.key===k);
      if(index>=0)draft.splice(index,1);
      else{
        if(draft.length&&draft[0].book!==l.book){say(`Your slip is at ${bookNames[draft[0].book]||draft[0].book}. Clear it to switch sportsbooks.`);return;}
        const other=draft.findIndex(r=>group(r)===group(l));
        if(other>=0){draft.splice(other,1);say('Replaced the previous side or line for this player statistic.');}
        else if(draft.length>=12){say('Your slip can hold up to 12 picks. Remove a pick to add another.');return;}
        draft.push({...l,key:k});
      }
      priceValue=view.price='';persist();draw();drawSlip();
    }
    function draw(){
      const term=search.value.toLowerCase().trim();
      const shown=legs.filter(l=>(!book.value||l.book===book.value)&&(!sport.value||l.sport===sport.value)&&(!freshness.value||(freshness.value==='current'?current(l):!current(l)))&&(!game.value||l.event_id===game.value)&&(!market.value||l.market===market.value)&&(!side.value||l.side===side.value)&&`${l.player} ${l.event_name}`.toLowerCase().includes(term));
      count.textContent=`${shown.length} matching sides · ${shown.filter(current).length} current · ${Math.min(limit,shown.length)} shown`;cards.replaceChildren();more.hidden=shown.length<=limit;
      if(!shown.length){
        if(legs.length){cards.append(el('p',book.value&&!legs.some(l=>l.book===book.value)?`No ${bookNames[book.value]||book.value} props have been saved for this day yet.`:freshness.value==='current'?'No current prices match. Choose All saved props today to browse older prices.':'No props match these filters. Try Reset filters.','empty'));return;}
        const availability=data.availability||{},empty=el('section',undefined,'empty');
        empty.append(el('h3',availability.message||"No player-prop prices have been saved for today's games yet."));
        if(availability.last_observed_at)empty.append(el('p',`Latest saved props for upcoming games: ${when(availability.last_observed_at)}.`,'muted'));
        if(availability.reason!=='missing_paired_reference'){
          const minutes=Number(availability.max_quote_age_seconds||300)/60;
          empty.append(el('p',`Adding a pick needs a sportsbook price updated within ${minutes} minutes. Older saved prices remain viewable and disabled.`,'muted'));
        }
        empty.append(el('p',availability.collection_hint||'Player-prop scans run closer to game time. You can review saved predictions now.','muted'));
        empty.append(el('p',availability.refresh_hint||'Refresh reloads saved quotes; it does not request new sportsbook prices.','muted small'));
        const predictions=el('button','View predictions','secondary');predictions.type='button';predictions.addEventListener('click',()=>openTab('predictions'));empty.append(predictions);
        cards.append(empty);return;
      }
      for(const l of shown.slice(0,limit)){
        const card=el('article',undefined,'lab-leg');card.dataset.key=key(l);card.dataset.expires=l.expires_at;card.classList.toggle('saved-price',!current(l));
        const top=el('div',undefined,'lab-leg-top');top.append(el('span',l.sport.toUpperCase(),'sport'),el('span',bookNames[l.book]||l.book,'muted small'));card.append(top,el('h3',l.player));
        card.append(el('p',`${selection(l)} ${l.market_label||markets.get(l.market)}`,'leg-pick'),el('p',`${l.event_name} · ${when(l.commence_time)}`,'game'));
        card.append(el('p',current(l)?'Current saved price':l.price_status||'Needs fresh price','quote-state'+(current(l)?'':' expired')));
        metrics(card,l);
        const detail=el('details',undefined,'leg-evidence');detail.append(el('summary','Forecast & price details'));
        detail.append(el('p',`Market estimate: ${percent(l.probability)}. Model chance is for this exact side and line.`,'muted small'));
        if(l.probability_note)detail.append(el('p',l.probability_note,'muted small'));
        if(l.reference_books?.length)detail.append(el('p','Reference books: '+l.reference_books.map(b=>bookNames[b]||b).join(', '),'muted small'));
        detail.append(el('p',l.model_at?`Forecast saved ${when(l.model_at)} · ${l.model_version||'Saved model'}`:data.enrichment_pending?'Saved forecast details are loading.':'No matching saved forecast is available.','muted small'));
        detail.append(el('p',`Quote observed ${when(l.observed_at)} · expires ${when(l.expires_at)}`,'muted small'));card.append(detail);
        const added=draft.some(r=>r.key===key(l)),button=el('button',added?'Remove from slip':current(l)?'Add to slip':'Needs fresh price',added?'secondary':'primary');button.type='button';button.dataset.add='true';button.disabled=!current(l);button.setAttribute('aria-label',`${added?'Remove':'Add'} ${l.player} ${selection(l)} ${l.market_label||markets.get(l.market)} ${added?'from':'to'} slip`);button.setAttribute('aria-pressed',String(added));button.addEventListener('click',()=>choose(l));card.append(button);cards.append(card);
      }
    }
    async function drawSlip(){
      const emptyLab=!legs.length&&!draft.length;slip.hidden=emptyLab;layout.classList.toggle('lab-empty',emptyLab);
      const serial=++epoch;handoff=null;summary.replaceChildren(el('strong',`Your slip · ${draft.length} ${draft.length===1?'pick':'picks'}`),el('span',draft.length?(bookNames[draft[0].book]||draft[0].book):'Review your picks','muted small'));
      body.replaceChildren();const head=el('div',undefined,'slip-head');head.append(el('h2','Your betslip'));
      if(draft.length){const clearButton=el('button','Clear','text-button');clearButton.type='button';clearButton.addEventListener('click',()=>{clear();priceValue='';say('');draw();drawSlip();});head.append(clearButton);}body.append(head);
      if(!draft.length){body.append(el('p','Add picks to compare them here, then open your sportsbook.','muted'));return;}
      for(const l of draft){
        const item=el('article',undefined,'slip-leg');item.append(el('strong',l.player),el('p',`${selection(l)} ${l.market_label||markets.get(l.market)||l.market}`,'leg-pick'));
        item.append(el('p',`${l.event_name} · ${odds(l.price)}`,'muted small'));
        item.append(el('p',`Model ${l.model_probability==null?'—':percent(l.model_probability)} · prediction ${l.model_prediction==null?'—':Number(l.model_prediction).toFixed(1)}`,'muted small'));
        if(!current(l))item.append(el('p',l.missing?'This pick is no longer in the current list.':'This saved price expired. Refresh prices.','slip-warning'));
        const remove=el('button','Remove','text-button');remove.type='button';remove.setAttribute('aria-label',`Remove ${l.player} ${selection(l)} from betslip`);remove.addEventListener('click',()=>{draft=draft.filter(r=>r.key!==l.key);priceValue=view.price='';persist();draw();drawSlip();});item.append(remove);body.append(item);
      }
      const valid=draft.every(current),sameGame=new Set(draft.map(l=>l.event_id)).size<draft.length;
      if(draft.length<2)body.append(el('p','Add one more pick to compare a parlay. You can open this single pick now.','muted small'));
      const calc=el('form',undefined,'slip-calculator'),priceLabel=el('label','Sportsbook combined odds'),price=el('input');price.id='lab-combined-price';price.type='number';price.step='1';price.placeholder=sameGame?'Enter the book’s parlay price, e.g. +450':'Optional, e.g. +450';price.value=priceValue;priceLabel.append(price);calc.append(priceLabel);
      price.addEventListener('input',()=>{priceValue=view.price=price.value;resultNode.replaceChildren();});
      const calculate=el('button','Compare parlay probabilities','secondary');calculate.type='submit';calculate.disabled=!canCalculate();calc.append(calculate);body.append(calc);
      if(!canCalculate())body.append(el('p','Combined probabilities need current prices and supported probability evidence for every pick. You can still open fresh picks in your sportsbook.','muted small'));
      resultNode=el('div',undefined,'slip-results');resultNode.setAttribute('role','status');body.append(resultNode);
      calc.addEventListener('submit',async event=>{event.preventDefault();calculate.disabled=true;const target=resultNode;target.replaceChildren(el('p','Calculating…','muted small'));try{const r=await api('/parlay/evaluate',{method:'POST',body:JSON.stringify({...payload(),price:price.value===''?null:Number(price.value)})});if(serial!==epoch||!layout.isConnected)return;target.replaceChildren();appendMetrics(target,[{label:'Model parlay chance',value:r.model_estimate?percent(r.model_estimate.joint):'Unavailable'},{label:'Market parlay chance',value:percent(r.joint)}]);target.append(el('p','Available estimates allow for correlations. They are research estimates, not a guarantee.','muted small'));if(r.needs_sportsbook_price)target.append(el('p','The sportsbook sets the combined odds for picks from the same game. Enter those odds to compare EV.','muted small'));else appendMetrics(target,[{label:'Odds used',value:odds(r.price)},{label:'Model EV',value:r.model_estimate?.ev==null?'Unavailable':percent(r.model_estimate.ev)}]);}catch(error){target.replaceChildren(el('p',error.message,'notice'));}finally{calculate.disabled=!canCalculate();}});
      const open=el('button',`Open ${bookNames[draft[0].book]||draft[0].book}`, 'primary slip-open');open.type='button';open.disabled=true;const status=el('p',valid?'Checking sportsbook links…':'Refresh prices or remove unavailable picks to continue.','muted small');status.setAttribute('role','status');body.append(open,status);
      const links=el('div',undefined,'slip-links');body.append(links);
      function individual(info){links.replaceChildren();for(const leg of info.legs){const label=`${leg.player} ${selection(leg)} ${leg.market}`;if(leg.link)actionLink(links,label,leg.link);else links.append(el('p',`${label}: select manually in ${info.book_name}.`,'muted small'));}}
      open.addEventListener('click',async()=>{
        if(!draft.every(current)){status.textContent='A saved price expired. Refresh before opening your sportsbook.';return;}
        const popup=handoff?.url?window.open('about:blank','_blank'):null;
        if(popup){popup.opener=null;popup.document.title='Preparing your betslip';popup.document.body.textContent='Checking your saved picks…';}
        open.disabled=true;
        try{const info=await api('/parlay/slip',{method:'POST',body:JSON.stringify(payload())});if(serial!==epoch||!layout.isConnected){popup?.close();return;}
          if(info.url){if(popup)popup.location.replace(info.url);else{links.replaceChildren();actionLink(links,`Continue to ${info.book_name}`,info.url);}status.textContent='Review every selection and the final price in the sportsbook. Nothing has been placed.';}
          else{popup?.close();individual(info);status.textContent='A combined link is unavailable. Open the picks below and build the parlay in the sportsbook.';}
        }catch(error){popup?.close();status.textContent=error.message;}finally{open.disabled=!draft.every(current);}
      });
      const copy=el('button','Copy picks','text-button');copy.type='button';copy.addEventListener('click',async()=>{const text=[bookNames[draft[0].book]||draft[0].book,...draft.map(l=>`${l.player} ${selection(l)} ${l.market_label||l.market} (${odds(l.price)}) · ${l.event_name}`)].join('\n');try{await navigator.clipboard.writeText(text);status.textContent='Picks copied.';}catch{const area=el('textarea');area.value=text;area.readOnly=true;links.append(area);area.select();status.textContent='Select and copy these picks.';}});body.append(copy);
      body.append(el('p','Review every selection and current price in the sportsbook. Opening it does not place a wager.','muted small'));
      if(sameGame)body.append(el('p','Same-game odds come from the sportsbook; multiplying individual prices is not its final price.','muted small'));
      if(valid){try{const info=await api('/parlay/slip',{method:'POST',body:JSON.stringify(payload())});if(serial!==epoch||!layout.isConnected)return;handoff=info;open.textContent=info.url?`Open ${info.book_name} with ${draft.length} ${draft.length===1?'pick':'picks'}`:'Open picks individually';open.disabled=false;status.textContent=info.url?'Your selections are ready to review at the sportsbook.':'Some picks cannot be combined into one link. You can open them individually.';}catch(error){if(serial===epoch)status.textContent=error.message;}}
    }
    for(const control of [book,game,market,side,sport,freshness,search])control.addEventListener(control===search?'input':'change',()=>{limit=24;draw();});
    reset.addEventListener('click',()=>{for(const input of [book,game,market,side,sport,freshness,search]){input.value='';view.filters[input.id]='';}limit=view.limit=24;draw();});
    more.addEventListener('click',()=>{limit+=24;view.limit=limit;draw();});
    if(changed)say('Some odds changed since your last visit. Your slip shows the current saved prices.');
    draw();drawSlip();
    const timer=setInterval(()=>{if(!layout.isConnected){clearInterval(timer);return;}for(const card of cards.querySelectorAll('[data-expires]')){if(Date.parse(card.dataset.expires)<=Date.now()){const button=card.querySelector('[data-add]');button.disabled=true;button.textContent='Price expired';}}if(draft.some(l=>!current(l))){for(const button of body.querySelectorAll('.slip-open,.slip-calculator button'))button.disabled=true;}},5000);
  }
  async function browse(options={}){browseSeed=options;await openTab('parlay');}
  async function addFrom(identity){
    if(!state.me)throw new Error('Connect this device first.');
    const session=state.me;let data;
    for(let attempt=0;attempt<30;attempt++){
      data=await api('/panels/parlay');
      if(data.status!=='loading')break;
      await new Promise(resolve=>setTimeout(resolve,500));
    }
    if(!state.me||state.me!==session)throw new Error('Your session changed. Try again.');
    if(data?.status!=='ready')throw new Error('Current prices are still loading. Open Parlay Lab and try again.');
    const leg=(data.legs||[]).find(l=>key(l)===key(identity));
    if(!leg||leg.current===false||Date.parse(leg.expires_at)<=Date.now())throw new Error('This exact pick is no longer current. Find fresh prices in Parlay Lab.');
    if(leg.price!==identity.price)throw new Error('The odds changed. Review the new price in Parlay Lab before adding it.');
    if(draft.length&&draft[0].book!==leg.book)throw new Error(`Your slip is at ${bookNames[draft[0].book]||draft[0].book}. Clear it in Parlay Lab before switching books.`);
    const match=draft.findIndex(r=>group(r)===group(leg));
    if(match<0&&draft.length>=12)throw new Error('Your slip has 12 picks. Remove one in Parlay Lab first.');
    if(match>=0)draft.splice(match,1);
    draft.push({...leg,key:key(leg)});persist();await openTab('parlay');
  }
  return {render,browse,addFrom};
})();
