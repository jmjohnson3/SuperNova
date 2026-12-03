'use strict';
function renderToday(root,data){
  const games=data.games||[],health=data.health||[];
  appendMetrics(root,[{label:'Upcoming games',value:games.filter(g=>Date.parse(g.start)>Date.now()).length},{label:'Games with fresh quotes',value:games.filter(g=>g.collection==='Fresh saved quote').length},{label:'Collection issues',value:games.filter(g=>g.collection==='No fresh quote in active window').length}]);
  const actions=el('div',undefined,'today-actions');for(const [label,key]of [['Find prices','parlay'],['See predictions','predictions'],['Model progress','models']]){const b=el('button',label,'secondary');b.addEventListener('click',()=>openTab(key));actions.append(b);}root.append(actions);
  if(data.issues?.length)root.append(el('p',data.issues.join(' · ')+'. Missing data does not mean a successful run.','notice'));
  if(!games.length)root.append(el('p',data.issues?.length?'The saved schedule could not be fully read.':'No games are saved in the next 24 hours or the last three hours.','empty'));
  const grid=el('div',undefined,'today-grid');
  const now=Date.now(),ordered=[...games].sort((a,b)=>Number(Date.parse(a.start)<=now)-Number(Date.parse(b.start)<=now)||Date.parse(a.start)-Date.parse(b.start));
  for(const game of ordered){const card=el('article',undefined,'panel today-game'),tag=el('div',undefined,'view-card-top');tag.append(el('span',sportNames[game.sport]||game.sport,'sport'),el('span',game.collection,'collection-state'));card.append(tag,el('h3',`${game.away} @ ${game.home}`),el('p',when(game.start),'game'));
    const dl=el('dl',undefined,'record-fields');
    const add=(label,text)=>dl.append(el('dt',label),el('dd',text));
    for(const [key,label]of [['games','Game forecast'],['props','Player forecasts']]){const f=game.forecasts?.[key]||{};add(label,(f.status||'Unknown')+(f.at?' · '+when(f.at):''));}
    add('Last quote update',game.quote_at?`${when(game.quote_at)} · ${quoteAge(game.quote_at)}`:'No matched saved quote');
    if(game.collected_at)add('Collected',when(game.collected_at));
    if(game.plan?.lines_from)add('Game-line scans from',when(game.plan.lines_from));
    if(game.plan?.props_from)add('Prop scans from',when(game.plan.props_from));
    if(game.plan?.selection_from)add('Paper selection window',`${when(game.plan.selection_from)} – ${when(game.plan.selection_until)}`);
    if(!game.plan?.lines_from&&!game.plan?.props_from)add('Scan plan','Not verified for this sport');
    card.append(dl);grid.append(card);
  }root.append(grid);
  const sources=el('section',undefined,'panel today-health');sources.append(el('h2','Collection health'));
  for(const row of health){const item=el('div',undefined,'health-row');item.append(el('strong',row.source),el('span',row.status),el('span',when(row.at),'muted small'));if(row.note)item.append(el('p',row.note,'muted small'));sources.append(item);}root.append(sources);
}
