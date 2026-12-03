// Exact-offer handoff from other tabs. No browser, database or outbound requests.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../src/sports_sniper/mobile/static/parlay.js'),'utf8');
function fixture(){
  const saved=new Map(),opened=[];
  const leg={id:1,sport:'nba',book:'fanduel',event_id:'game',player_key:'player',market:'player_points',line:24.5,side:'over',price:-110,expires_at:new Date(Date.now()+60000).toISOString()};
  const context={document:{addEventListener(){}},sessionStorage:{getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v),removeItem:k=>saved.delete(k)},
    state:{me:{id:'fixture'}},bookNames:{fanduel:'FanDuel',draftkings:'DraftKings'},setTimeout,
    data:{status:'ready',legs:[leg]},openTab:async key=>opened.push(key)};
  context.api=async()=>context.data;
  vm.createContext(context);vm.runInContext(source+'\nglobalThis.lab=ParlayLab;',context);
  return {context,leg,opened,draft:()=>JSON.parse(saved.get('supernova-parlay-slip-v1')||'[]')};
}
test('matching offer opens the shared slip and replaces another side',async()=>{
  const f=fixture();await f.context.lab.addFrom({...f.leg});
  assert.equal(f.draft().length,1);assert.deepEqual(f.opened,['parlay']);
  f.context.data.legs=[{...f.leg,id:2,side:'under'}];
  await f.context.lab.addFrom({...f.context.data.legs[0]});
  assert.equal(f.draft().length,1);assert.equal(f.draft()[0].side,'under');
});
test('changed price, missing exact line and expired quotes do not create picks',async()=>{
  for(const change of [{current:false},{price:-125},{line:25.5},{expires_at:new Date(Date.now()-1000).toISOString()}]){
    const f=fixture();const original={...f.leg};f.context.data.legs=[{...f.leg,...change}];
    await assert.rejects(f.context.lab.addFrom(original));assert.deepEqual(f.draft(),[]);
  }
});
test('books cannot be mixed and logout cancels an in-flight add',async()=>{
  const f=fixture();await f.context.lab.addFrom({...f.leg});
  const other={...f.leg,book:'draftkings',id:2};f.context.data.legs=[other];
  await assert.rejects(f.context.lab.addFrom(other),/switching books/);assert.equal(f.draft().length,1);
  const g=fixture();g.context.api=async()=>{g.context.state.me=null;return g.context.data;};
  await assert.rejects(g.context.lab.addFrom({...g.leg}),/session changed/);assert.deepEqual(g.draft(),[]);
});
