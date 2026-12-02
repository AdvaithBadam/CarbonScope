import React,{useMemo,useState} from 'react';
import {Link,useLocation,useNavigate} from 'react-router-dom';
import {MapPinned,Scan} from 'lucide-react';
import {examples,matchExample} from './examples';
import ApplicationAdvice from './ApplicationAdvice';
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
  const savedExample = matchExample(parsed.geometry);
  function edit(value){setText(value);setError('');}
  async function submit(e){
    e.preventDefault();if(!parsed.geojson||busy)return;
    if(savedExample){navigate('/results/example/'+savedExample.id);return;}
    setError('');setBusy(true);
    const body={geojson:parsed.geojson};
    try{
      let result;
      try { result=await post('/screen',body); }
      catch(screenError) {
        if(screenError.status!==503) throw screenError;
        const cover=await post('/worldcover',body);
        navigate('/results',{state:{cover}});
        return;
      }
      navigate('/results',{state:{result}});
    }
    catch(e){setError(e.message);}finally{setBusy(false);}
  }
  return <><header className="intro"><div className="kicker">Land screening</div><h1>Check your land</h1><p>Preview your Karnataka parcel and screen it under BM FR05.002.</p></header>
    <div className="split"><form className="panel" onSubmit={submit}><label htmlFor="parcel">Parcel boundary</label>
    <p>Paste GeoJSON or choose a sample boundary to explore its saved 2021 land-cover analysis.</p><div className="actions" role="group" aria-label="Example parcels">{examples.map(item => <button type="button" key={item.id} aria-pressed={savedExample?.id===item.id} disabled={busy} onClick={()=>edit(JSON.stringify(item.parcel,null,2))}>{item.label}</button>)}</div><textarea id="parcel" className="code" value={text} disabled={busy} onChange={e=>edit(e.target.value)} placeholder='{"type": "Polygon", "coordinates": […]}'/>
    <details><summary>What is GeoJSON format?</summary><p>GeoJSON describes a shape using coordinates. Enter the corners of your parcel in longitude, latitude order and repeat the first corner to close the polygon.</p></details>
    {(parsed.error||error)&&<p className="error" role="alert">{parsed.error||error}</p>}
    <div className="actions"><button className="primary" disabled={busy||!parsed.geometry}>{savedExample?'View saved analysis':busy?'Screening parcel…':'Screen parcel'}</button></div></form>
    <section className="panel"><h2><MapPinned size={21}/> Boundary preview</h2><LandMap geometry={parsed.geometry}/><p>{parsed.geometry?'Your submitted boundary is outlined on the map.':'The map starts in Karnataka. Add a boundary to zoom to your parcel.'}</p></section></div></>;
}

export function Results(){
  const {result,cover}=useLocation().state || {};
  if(cover){
    const total=cover.counts.reduce((sum,[,count])=>sum+count,0);
    return <><header className="intro"><div className="kicker">ESA WorldCover · {cover.year}</div><h1>Should you pursue an application?</h1><Link to="/land">Return to your boundary</Link></header>
      <div className="split"><section className="panel"><ApplicationAdvice kind={cover.assessment}/><h3>Land-cover evidence</h3>
      <p>ESA WorldCover classified {total.toLocaleString()} pixel centres inside your parcel in 2021.</p>
      <ul>{cover.counts.map(([label,count])=><li key={label}>{label} · {count.toLocaleString()} pixels ({(100*count/total).toFixed(2)}%)</li>)}</ul>
      <a href={'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/'+cover.tile}>Source GeoTIFF · ESA WorldCover 2021 v200</a></section>
      <section className="panel"><h2>Analysed boundary</h2><LandMap geometry={cover.geometry}/></section></div></>;
  }
  if(!result)return <section className="panel"><h1>Screening results</h1><p>Submit a parcel to see its results.</p><Link to="/land">Check your land</Link></section>;
  return <><header className="intro"><div className="kicker">BM FR05.002</div><h1>Screening results</h1><Link to="/land">Return to your boundary</Link></header><div className="split">
    <section className="panel"><div className={'verdict '+result.traffic_light}><Scan size={18}/>{result.scoring.label||result.traffic_light}</div><p>{result.feedback.summary}</p>
    {result.feedback.sections?.filter(s=>s.heading!=='Result').map(s=><details key={s.heading} open={s.basis==='missing_information'}><summary>{s.heading}</summary><ul>{s.lines.map((line,i)=><li key={i}>{line.replace(/^- /,'')}</li>)}</ul></details>)}</section>
    <section className="panel"><h2>Parcel suitability map</h2><LandMap geometry={result.parcel.geometry} tone={result.traffic_light}/><p>Colour represents the preliminary result for the whole parcel.</p></section></div></>;
}
