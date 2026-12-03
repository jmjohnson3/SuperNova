'use strict';
// Presentation only. Original records remain available in details and exports.
const ViewCards=(()=>{
  const missing=v=>v==null||v===''||v==='-'||v==='Unknown';
  const value=v=>missing(v)?'—':display(v);
  const labels={open:'Pending',won:'Won',lost:'Lost',push:'Push',void:'Void',pending:'Pending',
    nba:'NBA',nfl:'NFL',ncaaf:'NCAA football',mlb:'MLB',fanduel:'FanDuel',draftkings:'DraftKings',espnbet:'ESPN BET'};
  const friendly=v=>labels[v]||value(v);
  const words=s=>String(s).replaceAll('_',' ').replace(/\bclv\b/gi,'closing value').replace(/\bev\b/gi,'EV');
  const guides={
    board:['Compare the saved offer','Model chance is a separate forecast. Estimated EV is expected profit per dollar at the saved price. Open the book to verify its current line and odds.'],
    predictions:['Read a forecast','Prediction is the expected stat or score. Model over is the chance of beating the displayed line. A lean shows the model’s direction; it is not a betting approval.'],
    paper:['Read your record','These are paper entries. Won, lost, push and void are separate outcomes. Use the strategy and replay filters to compare like with like; paper profit is not actual account profit.'],
    performance:['Compare the evidence','Paper results use original saved prices. Checked-price results use recorded account checks. ROI is profit divided by stake; missing checks remain missing.'],
    models:['Compare model accuracy','Lower MAE and Brier scores are better. MAE measures stat error; Brier measures probability error. Compare models on the same games and offers.'],
    backtest:['Read historical results','Results describe past stored prices. Rows can overlap, and the highest return is not an approved strategy. Keep uncertainty intervals beside ROI.'],
    shortlist:['Follow the frozen comparison','These strategy variants stay fixed. Evidence counts permit a review, not automatic betting approval. Account checks remain separate from public-feed observations.'],
    profit:['Separate paper and real money','Original-price paper results, checked-price scenarios, and actual net profit are different measures. Costs and missing checks stay visible; overlapping scenarios must not be added together.'],
    movement:['Read a price change','First odds means the first saved observation, not necessarily opening odds. A better saved price may already be unavailable.'],
    radar:['Read a workload signal','Compare recent minutes or opportunities with the player’s earlier average. This signal does not verify an injury or establish a betting edge.'],
    arbs:['Compare both sides','Both books’ offers need to be available. Return if miss and return if middle describe different outcomes; a saved cross-book comparison is not guaranteed profit.'],
    'nfl-report':['Read a matchup packet','Matchup notes, predictions, and prices retain their saved times. Links open the sportsbook; older packet prices may no longer be offered.'],
    longshots:['Read a long-odds offer','Higher payouts come with lower win rates. Offers without enough pricing evidence stay in their separate research section.']
  };
  function guide(root,key){const content=guides[key];if(!content)return;const d=el('details',undefined,'view-guide');d.append(el('summary',content[0]),el('p',content[1]));root.append(d);}
  function metrics(parent,row,specs,used){
    const dl=el('dl',undefined,'view-metrics');
    for(const spec of specs){const [key,label]=Array.isArray(spec)?spec:[spec,spec];used?.add(key);const cell=el('div');cell.append(el('dt',label),el('dd',value(row[key])));dl.append(cell);}
    parent.append(dl);
  }
  function fields(parent,row,keys,used){const dl=el('dl',undefined,'record-fields');for(const key of keys){if(!(key in row))continue;used?.add(key);dl.append(el('dt',words(key)),el('dd',value(row[key])));}if(dl.children.length)parent.append(dl);}
  function details(parent,row,used){const keys=Object.keys(row).filter(k=>!k.startsWith('_')&&!used.has(k));if(!keys.length)return;const d=el('details',undefined,'record-more');d.append(el('summary','Details & source'));fields(d,row,keys);parent.append(d);}
  function button(parent,text,fn,primary=false){const b=el('button',text,primary?'primary':'secondary');b.type='button';b.addEventListener('click',async()=>{b.disabled=true;try{await fn();}catch(e){message(e.message);}finally{b.disabled=false;}});parent.append(b);return b;}
  function addToSlip(parent,identity){return button(parent,'Add to slip',()=>ParlayLab.addFrom(identity),true);}
  function findPrices(parent,player){button(parent,'Find current prices',()=>ParlayLab.browse({player}));}
  function card(row,section,key){
    const card=el('article',undefined,'record-card view-card'),used=new Set();
    const prop=('Player'in row&&'Projection'in row),game='Model spread'in row,ledger=section.kind==='ledger';
    const titleKey=(prop?'Player':game?'Game':ledger?'Pick':null)||['Offer','Bet','Player','Rule','Group','Model','Market','Game'].find(k=>k in row);
    if(titleKey)used.add(titleKey);const top=el('div',undefined,'view-card-top'),tags=el('div',undefined,'view-tags');
    for(const name of ['Sport', 'Book'in row?'Book':'Line from'])if(!missing(row[name])){tags.append(el('span',friendly(row[name]),name==='Sport'?'sport':'book-chip'));used.add(name);}
    if(ledger){const status=String(row.Status||'unknown').toLowerCase();top.append(el('span',friendly(status),'result-chip result-'+status));used.add('Status');if(row.Replayed==='Yes')tags.append(el('span','Replay','book-chip'));}
    if('_current'in row){card.dataset.expires=row._expires_at;const live=row._current&&Date.parse(row._expires_at)>Date.now();top.append(el('span',live?'Current quote':'Expired quote','quote-state'+(live?'':' expired')));}
    top.prepend(tags);if(top.textContent)card.append(top);card.append(el('h3',titleKey?friendly(row[titleKey]):section.title));
    if(row.Game&&titleKey!=='Game'){card.append(el('p',value(row.Game),'game'));used.add('Game');}
    if(prop){
      card.append(el('p',`${value(row.Stat)}${missing(row.Team)?'':' · '+row.Team}`,'view-subtitle'));used.add('Stat');used.add('Team');
      metrics(card,row,[['Projection','Model prediction'],['Line','Book line'],['Model: over','Model over']],used);
      const prices=el('div',undefined,'price-comparison');for(const side of ['Over','Under'])if(!missing(row[side+' odds'])){prices.append(el('span',`${side} ${value(row.Line)}  ${row[side+' odds']}`));used.add(side+' odds');}if(prices.children.length)card.append(prices);
      fields(card,row,['Likely range','Market: over','Starts'],used);
      const actions=el('div',undefined,'record-actions');if(['NBA','NFL'].includes(row.Sport))findPrices(actions,row.Player);card.append(actions);
    }else if(game){
      const comparison=el('div',undefined,'forecast-comparison');
      for(const [title,model,line,lean]of [['Spread','Model spread','Line','Spread lean'],['Total','Model total','Total line','Total lean']]){
        const block=el('section');block.append(el('h4',title));metrics(block,row,[[model,'Model'],[line,'Book line']],used);
        if(!missing(row[lean]))block.append(el('p','Model lean: '+row[lean],'forecast-lean'));used.add(lean);comparison.append(block);
      }card.append(comparison);fields(card,row,['Starts'],used);
    }else if(ledger){
      metrics(card,row,[['Odds','Taken odds'],['Paper profit','Paper profit'],['Actual stat','Final stat']],used);
      fields(card,row,['Paper stake','Strategy','Entered'],used);
    }else if('Latest odds'in row){
      metrics(card,row,[['First odds','First saved'],['Latest odds','Latest saved'],['Best saved odds','Best saved']],used);fields(card,row,['Best book','Break-even change','Latest seen'],used);
    }else if('Earlier average'in row){
      card.append(el('p',value(row.Signal),'view-subtitle'));used.add('Signal');metrics(card,row,[['Earlier average','Earlier average'],['Recent average','Recent average'],['Change','Change']],used);fields(card,row,['Team','Last game'],used);
      const actions=el('div',undefined,'record-actions');findPrices(actions,row.Player);card.append(actions);
    }else if('Return if miss'in row){
      card.append(el('p',`${value(row.Statistic)} · ${value(row.Type)}`,'view-subtitle'));used.add('Statistic');used.add('Type');
      fields(card,row,['Over','Under'],used);metrics(card,row,['Return if miss','Return if middle','Break-even chance'],used);
    }else if(section.kind==='model_accuracy'){
      card.append(el('p',`${value(row.Stat)} · compared with ${value(row.Baseline)}`,'view-subtitle'));
      used.add('Stat');used.add('Baseline');
      metrics(card,row,row.Stat==='Minutes'?['Candidate MAE','Baseline MAE','Games']:['Candidate RMSE','Baseline RMSE','Games'],used);
      fields(card,row,['Player-games','95% gain interval','98.75% gain interval','Interval measures','Report status','Report saved'],used);
    }else if(section.kind==='model_probability'){
      metrics(card,row,['Candidate Brier','Production Brier','Market Brier'],used);
      fields(card,row,['Games','Offers','Cohort','95% gain vs production','95% gain vs market','Evidence','Report saved'],used);
    }else if('Odds'in row){
      const specs=[['Odds','Sportsbook odds']];if('Model prediction'in row)specs.push('Model prediction');else if('Model projection'in row)specs.push(['Model projection','Prediction']);if('Model chance'in row)specs.push('Model chance');if('Market chance'in row)specs.push('Market chance');if('Estimated EV'in row)specs.push('Estimated EV');
      metrics(card,row,specs,used);if(row._quote_at){const age=el('p','Quote age: ','muted small');age.append(quoteClock(row._quote_at));card.append(age);}fields(card,row,['Seen','Market','Evidence'],used);
      if(missing(row['Model chance']))card.append(el('p','No model probability was saved for this exact offer.','muted small'));
    }else{
      const preferred=['W–L–P','W-L-P','W–L','Paper profit','ROI','95% interval','Brier','MAE','Selected completed','Account checks with exact closes','Review','Settled','Bets'];
      const keys=preferred.filter(k=>k in row&&!used.has(k));
      if(keys.length)metrics(card,row,keys.slice(0,3),used);
      const more=Object.keys(row).filter(k=>!k.startsWith('_')&&!used.has(k));fields(card,row,more.slice(0,keys.length?3:5),used);
    }
    if(!prop&&!game){const actions=el('div',undefined,'record-actions');
      if(row._parlay&&row._current&&Date.parse(row._expires_at)>Date.now())addToSlip(actions,row._parlay);
      if(ledger){const d=el('details',undefined,'record-more');d.append(el('summary','Links & price-check record'));rowActions(d,row);if(d.children.length>1)card.append(d);}
      else rowActions(actions,row);
      if(actions.children.length)card.append(actions);
    }
    details(card,row,used);return card;
  }
  function overview(root,key,sections){
    if(key!=='paper')return;
    const rows=sections.flatMap(s=>filteredRows(s.rows||[]));
    const counts={Won:0,Lost:0,Push:0,Void:0,Pending:0,Unknown:0};
    for(const row of rows){const status=labels[String(row.Status).toLowerCase()]||'Unknown';counts[status in counts?status:'Unknown']++;}
    const box=el('section',undefined,'ledger-overview');box.append(el('p',`${rows.length} matching paper entries · each row retains its strategy`, 'muted small'));
    const list=el('div',undefined,'record-counts');for(const [label,n]of Object.entries(counts)){if(label==='Unknown'&&!n)continue;const item=el('div');item.append(el('strong',String(n)),el('span',label));list.append(item);}box.append(list);root.append(box);
  }
  const groups=[['Your day',['today']],['Find prices',['board','parlay','movement','arbs','longshots']],['Understand forecasts',['predictions','nfl-report','radar']],['Track results',['paper','performance','profit']],['Compare strategies',['shortlist','models','backtest']]];
  return {card,guide,overview,groups,friendly,addToSlip,findPrices};
})();
