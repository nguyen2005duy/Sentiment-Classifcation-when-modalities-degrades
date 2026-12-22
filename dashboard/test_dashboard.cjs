// Run with node dashboard/test_dashboard.cjs. No browser or npm dependencies.
const { readFileSync } = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = readFileSync(__dirname + '/index.html', 'utf8');
const script = html.match(/<script>([\s\S]+)<\/script>/)[1];
const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1]);
const nodes = Object.fromEntries(ids.map(id=>[id,{setAttribute(k,v){this[k]=v}}]));
const doc = {getElementById:id=>nodes[id], addEventListener(){}};
const context=vm.createContext({document:doc});
vm.runInContext(script,context);
const run=code=>vm.runInContext(code,context);
const act=context.act;
const result=()=>nodes.result.innerHTML;
assert.match(result(),/68,00%/);
assert.match(result(),/20,73%/);
act('condition:C');
assert.match(result(),/75,85%/);
act('toggle:V');
assert.match(result(),/−1,66/);
act('toggle:V');act('toggle:T');
assert.match(result(),/−5,45/);
act('condition:VAT');
assert.match(result(),/−7,85/);
act('ds:CMU-MOSEI');
assert.match(result(),/84,09%/);
assert.match(result(),/−3,06/);
for(const ds of ['MELD','CMU-MOSEI']){
  act('ds:'+ds);
  for(const m of ['all','Softmax','TMC','EF-TMC']){
    act('model:'+m);
    assert.equal(context.csvRows().length,9);
    for(const code of ['C','V','A','T','VA','VT','AT','VAT']){
      act('condition:C');
      for(const k of code) if(k!=='C') act('toggle:'+k);
      assert.equal(run('state.condition'),code);
      for(const metric of ['uar','acc2','macro_f1','ece']){
        act('metric:'+metric);
        assert.equal((result().match(/class="row selected"/g)||[]).length,1);
        assert.ok(!/NaN|undefined|Infinity/.test(result()));
        assert.ok(result().includes('id="row'+code+'" class="row selected"'));
      }
    }
  }
}
act('reset');act('ds:CMU-MOSEI');act('tab:n');
assert.match(result(),/17,26%/);assert.match(result(),/6,41%/);
assert.match(result(),/10,85/);assert.match(result(),/12,79/);
act('ds:MELD');
assert.match(result(),/19,97%/);assert.match(result(),/7,18%/);
act('view:visible');
assert.ok(context.csvRows().slice(1).every(row=>row.at(-1)>0));
for(const split of ['beam','holdout']) for(const ds of ['MELD','CMU-MOSEI'])
for(const face of ['mask','visible','absent']) for(const model of ['all','Softmax','TMC']){
  act('ds:'+ds);act('split:'+split);act('view:'+face);act('arch:'+model);
  assert.equal(result().includes('98,75%'),face==='mask'&&model==='all');
  assert.equal(context.csvRows().length,3);
  assert.ok(!/NaN|undefined|Infinity/.test(result()));
  for(const match of result().matchAll(/width:([.\d]+)%/g)) assert.ok(Number(match[1])<=100);
}
act('reset');act('tab:f');
assert.equal(run('state.condition'),'VAT');assert.equal(run('state.ds'),'MELD');
console.log('OK: 256 metric views, 36 speech views, switches, CSV rows and reset.');
