import React,{useEffect,useMemo,useRef,useState} from 'react';
import {Link,useLocation,useNavigate} from 'react-router-dom';
import {MapPinned} from 'lucide-react';
import {examples,matchExample} from './examples';
import Report from './Report';
import Inspection from './Inspection';
import {screenWithMinimum} from './screening';
import LandMap from './LandMap';
import {post} from './api';

function parseParcel(text) {
  if(!text.trim()) return {};
  try {
    const input=JSON.parse(text);
    const geojson=Array.isArray(input) ? {type:'Polygon',coordinates:typeof input[0]?.[0]==='number'?[input]:input} : input;
    const geometry=geojson?.type==='Feature'?geojson.geometry:geojson;
    const rings=geometry?.coordinates;
    if(geometry?.type!=='Polygon' || !Array.isArray(rings) || rings.length!==1)
      throw new Error('Use a Polygon with one outer boundary, or a Feature containing that Polygon.');
    const ring=rings[0];
    if(!Array.isArray(ring)||ring.length<4||!ring.every(p=>Array.isArray(p)&&p.length>=2&&Number.isFinite(p[0])&&Math.abs(p[0])<=180&&Number.isFinite(p[1])&&Math.abs(p[1])<=90))
      throw new Error('Use at least four positions in [longitude, latitude] order.');
    if(ring[0][0]!==ring.at(-1)[0]||ring[0][1]!==ring.at(-1)[1]) throw new Error('Close the boundary by repeating its first position at the end.');
    return {geojson,geometry};
  } catch(e) {return {error:e instanceof SyntaxError?'Enter valid JSON to preview this boundary.':e.message};}
}

export function CheckLand({text,setText}) {
  const [busy,setBusy]=useState(false),[error,setError]=useState('');
  const parsed=useMemo(()=>parseParcel(text),[text]),navigate=useNavigate();
  const request=useRef(null);
  const [stage,setStage]=useState('');
  useEffect(()=>()=>request.current?.abort(),[]);
  const savedExample = matchExample(parsed.geometry);
  function edit(value){setText(value);setError('');}
  async function submit(e){
    e.preventDefault();
    if(!parsed.geojson || request.current)return;
    const controller=new AbortController();
    request.current=controller;
    setError('');setBusy(true);setStage('Boundary validated. Screening request sent.');
    const body={geojson:parsed.geojson};
    async function analyse(){
      let state;
      try {state={result:await post('/screen',body,controller.signal)};}
      catch(e){
        if(e.status!==503 || controller.signal.aborted)throw e;
        setStage('Checking the historical WorldCover map.');
        state={cover:await post('/worldcover',body,controller.signal)};
      }
      const completedAt=new Date().toISOString();
      setStage('Preparing your preliminary report.');
      const id=parsed.geojson.properties?.name ?? parsed.geojson.id;
      return {...state,completedAt,name:typeof id==='string'||typeof id==='number'?String(id):undefined};
    }
    try{
      const state=await screenWithMinimum(analyse);
      if(!controller.signal.aborted)navigate('/results',{state});
    } catch(e){if(!controller.signal.aborted)setError(e.message);}
    finally{request.current=null;if(!controller.signal.aborted)setBusy(false);}
  }
  return <>{busy && <Inspection geometry={parsed.geometry} stage={stage}/>}<header className="intro"><div className="kicker">Land screening</div><h1>Check your land</h1><p>Preview your Karnataka parcel and screen it under BM FR05.002.</p></header>
    <div className="split"><form className="panel" onSubmit={submit}><label htmlFor="parcel">Parcel boundary</label>
    <p>Paste GeoJSON or choose a sample boundary to explore its saved 2021 land-cover analysis.</p><div className="actions" role="group" aria-label="Example parcels">{examples.map(item => <button type="button" key={item.id} aria-pressed={savedExample?.id===item.id} disabled={busy} onClick={()=>edit(JSON.stringify(item.parcel,null,2))}>{item.label}</button>)}</div><textarea id="parcel" className="code" value={text} disabled={busy} onChange={e=>edit(e.target.value)} placeholder='{"type": "Polygon", "coordinates": […]}'/>
    <details><summary>What is GeoJSON format?</summary><p>GeoJSON describes a shape using coordinates. Enter the corners of your parcel in longitude, latitude order and repeat the first corner to close the polygon.</p></details>
    {(parsed.error||error)&&<p className="error" role="alert">{parsed.error||error}</p>}
    <div className="actions"><button className="primary" disabled={busy||!parsed.geometry}>{busy?'Screening parcel…':'Analyse this parcel'}</button>{savedExample && <Link to={'/results/example/'+savedExample.id}>View saved example</Link>}</div></form>
    <section className="panel"><h2><MapPinned size={21}/> Boundary preview</h2><LandMap geometry={parsed.geometry}/><p>{parsed.geometry?'Your submitted boundary is outlined on the map.':'The map starts in Karnataka. Add a boundary to zoom to your parcel.'}</p></section></div></>;
}

export function Results(){
  const {state,key}=useLocation();
  if(!state?.result && !state?.cover)return <section><h1>Screening results</h1><p>Submit a parcel to see its results.</p><Link to="/land">Check your land</Link></section>;
  return <><Link to="/land">Return to your boundary</Link><Report key={key} state={state}/></>;
}
