import test from 'node:test';
import assert from 'node:assert/strict';
import {screenWithMinimum} from '../src/screening.js';

test('every submission starts analysis immediately and samples a fresh minimum',async()=>{
  const durations=[];
  for(const sample of [0,.34,.999]){
    let release,started=0,published=false;
    const result=screenWithMinimum(()=>{started++;return 'parcel';},()=>sample,(done,ms)=>{
      durations.push(ms);release=done;
    }).then(value=>{published=true;return value;});
    await Promise.resolve();
    assert.equal(started,1);
    assert.equal(published,false);
    release();
    assert.equal(await result,'parcel');
  }
  assert.deepEqual(durations,[3000,4000,5000]);
});

test('slow analysis waits for the response and failures propagate immediately',async()=>{
  let finish;
  const response=new Promise(resolve=>{finish=resolve;});
  let published=false;
  const result=screenWithMinimum(()=>response,()=>0,done=>done()).then(()=>{published=true;});
  await Promise.resolve();
  assert.equal(published,false);
  finish();
  await result;
  assert.equal(published,true);
  await assert.rejects(screenWithMinimum(()=>Promise.reject(Error('Satellite unavailable')),()=>0,()=>{}),/Satellite unavailable/);
});
