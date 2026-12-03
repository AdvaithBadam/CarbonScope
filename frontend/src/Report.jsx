import React, {useEffect,useState} from 'react';
import {Download} from 'lucide-react';
import {post} from './api';
import {decisions} from './ApplicationAdvice';
import LandMap from './LandMap';

function makeReport({result, cover, completedAt, name}, observation) {
  const parcel = result?.parcel || cover;
  const sections = [];
  const add = (heading, lines) => sections.push({heading, lines:lines.filter(Boolean)});
  const quality = result?.data_quality;
  const year = quality?.year ?? cover?.year;
  const source = result ? 'Sentinel-2 · Random Forest screening' : 'Historical lookup · ESA WorldCover 2021 v200';
  const counts = cover?.counts || [];
  const total = counts.reduce((sum, [,n]) => sum+n, 0);
  const bars = (result ? Object.entries(result.landcover?.fractions || {}).map(([label,share]) =>
    ({label:label.replaceAll('_',' '), percent:100*share})) :
    counts.map(([label,n]) => ({label,percent:100*n/total}))).sort((a,b)=>b.percent-a.percent);
  const denominator = result ? 'Share of classified sample points (%)' : 'Share of mapped pixel centres (%)';
  const advice = decisions[cover?.assessment];
  const verdict = result?.scoring.label || advice?.[0] || 'Insufficient information';
  const checks = result?.rules.checks || [];
  const light=result?.traffic_light || advice?.[3];
  const decision=result?.status==='no_satellite_data' ? 'Undetermined. Obtain usable observations before prioritising this parcel.' : {
    green:'Yes. Take this parcel forward to a field feasibility assessment.',
    orange:'Resolve the flagged conditions before commissioning a full project assessment.',
    red:'Pause this proposal and verify the flagged conflict before spending on an application.'
  }[light] || 'Undetermined. The screening result needs review.';
  const evidence=bars.slice(0,2).map(b=>b.label.toLowerCase()+' '+b.percent.toFixed(2)+'%').join(', ');
  add('Should you pursue further CCTS assessment?', [decision,
    evidence && `Main land-cover evidence for ${year}: ${evidence} (${cover?'mapped pixels':'classified sample points'}).`,
    cover?.assessment==='check_farming' && 'Start with a walk of the farm boundary. Mark land the owner can commit to trees while retaining productive fields, and record existing trees separately.',
    'This decision concerns the next assessment step under BM FR05.002. Credit issuance requires a documented baseline, additional carbon and independent validation.']);
  add('What does this mean for your land?', [
    result?.status==='no_satellite_data' && 'Insufficient satellite evidence for this parcel.',
    verdict, result?.feedback.summary || advice?.[1],
    cover && 'The ML service was unavailable. This assessment uses the installed historical map.',
    advice?.[2], ...checks.filter(c=>['fail','review'].includes(c.status)).map(c=>c.explanation)
  ]);
  if (result) {
    add('Supporting findings', checks.filter(c=>c.status==='pass').map(c=>c.explanation));
    add('Evidence to obtain next', (result.rules.missing_requirements || []).map(m=>m.description+' · '+m.reference));
  }
  add('Technical analysis', [
    name && 'Parcel: '+name, completedAt && 'Response received: '+new Date(completedAt).toISOString(),
    'Observation year: '+(year ?? 'unavailable'),
    Number.isFinite(parcel.area_km2) && `Area: ${parcel.area_km2.toFixed(4)} km² × 100 ≈ ${(parcel.area_km2*100).toFixed(2)} ha`,
    parcel.bbox && 'Bounds (west, south, east, north in degrees): '+parcel.bbox.map(n=>n.toFixed(5)).join(', '),
    quality && `Usable sample points: ${quality.points_used} / ${quality.points_requested} requested. Collection: ${quality.satellite_collection}.`,
    cover && 'Mapped pixels: '+total.toLocaleString()+' · '+cover.tile,
    result && 'Provisional score: '+result.scoring.score+' / 100. '+result.scoring.basis
  ]);
  add('Land-cover composition', [bars.length ?
    (cover ? 'Each bar equals class count divided by mapped pixel count, multiplied by 100.' :
    'Each bar estimates the share of the parcel from classified samples. Sampling coverage limits precision.') :
    'No classified samples were available.', ...counts.map(([label,n])=>label+': '+n.toLocaleString()+' pixels')]);
  if(result?.trends) {
    add('Satellite observations', ['NDVI describes vegetation greenness. NDWI responds to surface water. Water supply requires field verification.',
      ...['ndvi','ndwi'].map(key=>{
        const t=result.trends;
        return `${key.toUpperCase()}: ${t[key]?.replaceAll('_',' ')}. Median of sample means: ${t[key+'_mean'] ?? 'unavailable'} (unitless). Median slope: ${t[key+'_slope_per_year'] ?? 'unavailable'} index units/year.`;
      })]);
  }
  for(const s of result?.feedback.sections || []) {
    if(!['Result','Land-cover estimate','What the satellite data shows'].includes(s.heading)) add(s.heading,s.lines);
  }
  if(cover) add('Historical map and current condition',['WorldCover describes land use in 2021. Compare dated imagery with the proposed planting boundary and confirm seasonal flooding on site.',
    advice && 'BEE methodology reference: BM FR05.002, page '+advice[4]+'.',
    ...observation.lines]);
  const farming=cover?.assessment==='check_farming' || (result && bars[0]?.label==='cropland');
  if(farming && light==='green') {
    add('Planting options to investigate',[
      observation.climate,
      'Compare boundary planting with a mixed orchard on the areas the farmer marks for planting. Measure usable boundary length for the first option and net plantable hectares for the second.',
      'For red or gravelly soils in Karnataka’s transitional or irrigated tracts, UAS Dharwad documents teak on farm bunds. Ask the local extension officer to check soil depth, drainage and water for establishment before choosing it.',
      'For sites with assured rainfall, a Karnataka hill-zone trial combined sapota fruit trees with teak. Its 10 m × 10 m sapota spacing corresponds to 100 sapota positions per planted hectare before access paths and setbacks. Confirm water for sapota and labour for teak pruning.',
      'Source: Agroforestry Models for Different Agro-Ecological Regions in India, sections 6.2–6.3, UAS Dharwad. https://www.cifor-icraf.org/publications/downloads/Publications/PDFS/B17980.pdf#page=65']);
  } else {
    add('Planting decision',[advice?.[2] || (light==='green'?'Survey the proposed planting blocks and select locally adapted species with a forestry extension officer.':'Resolve the outstanding screening checks before preparing a species list or ordering seedlings.'),observation.climate]);
  }
  add('How to build a carbon estimate',['Record the species, trunk diameters and heights of existing trees in each proposed block. Keep dated photographs and document how the site would develop without the project.',
    'For the proposed planting, record net area or row length, spacing, planting date and survival at repeat inventories. A project assessor can use the applicable biomass method to compare carbon stocks over time against the baseline.',
    'The current evidence supports no parcel-level credit quantity. Oxygen released during photosynthesis is separate from verified carbon storage.']);
  return {source, denominator, sections, bars};
}

export default function Report({state}) {
  const [busy,setBusy]=useState(false), [error,setError]=useState('');
  const parcel=state.result?.parcel || state.cover;
  const [attempt,retry]=useState(0);
  const [sample,setSample]=useState(null),[issue,setIssue]=useState('');
  const [climate,setClimate]=useState('');
  useEffect(()=>{
    const controller=new AbortController();
    setClimate('Regional rainfall lookup pending.');
    post('/climate',{geojson:parcel.geometry},controller.signal).then(data=>{
      if(!controller.signal.aborted)setClimate(`NASA POWER regional rainfall, ${data.period}: approximately ${data.annual_mm} mm/year (annual mean daily precipitation × 365.25). Check dry-season water and drainage on the proposed planting rows. The grid estimate cannot establish irrigation supply.`);
    }).catch(e=>{if(!controller.signal.aborted)setClimate(e.message);});
    return ()=>controller.abort();
  },[parcel.geometry,attempt]);
  useEffect(()=>{
    if(!state.cover)return;
    const controller=new AbortController();
    setSample(null);setIssue('');
    post('/observations',{geojson:parcel.geometry},controller.signal)
      .then(data=>{if(!controller.signal.aborted)setSample(data);})
      .catch(e=>{if(!controller.signal.aborted)setIssue(e.message);});
    return ()=>controller.abort();
  },[state.cover,parcel.geometry,attempt]);
  const lines=sample ? [
    `Sentinel-2 observation on ${sample.date}: median NDVI ${sample.ndvi} (vegetation greenness), median NDWI ${sample.ndwi} (surface-water signal). Both indices are unitless.`,
    `Usable cells: ${sample.usable} of ${sample.inside} parcel cells (${(100*sample.usable/sample.inside).toFixed(1)}%) on the 20 m sampling grid. The indices describe only these cells. Cloud, shadow and other unclassified cells are excluded. Scene: ${sample.scene}.`,
    'Compare this observation with field photos from the same season. A single image cannot establish vegetation change, wetland status or irrigation supply.'
  ] : [issue || 'The separate Sentinel-2 observation was still pending when this report was prepared.'];
  const report=makeReport(state,{lines,climate});
  async function download(){
    setBusy(true);setError('');
    try {
      const blob=await post('/report.pdf',report);
      const url=URL.createObjectURL(blob);
      const a=document.createElement('a');
      a.href=url;a.download='carbonscope-analysis.pdf';a.click();
      window.setTimeout(()=>URL.revokeObjectURL(url),60000);
    } catch(e){setError(e.message);} finally{setBusy(false);}
  }
  return <><header className="intro"><div className="kicker">{report.source}</div><h1>Parcel analysis</h1>
    <button className="primary" disabled={busy} onClick={download}><Download size={18}/>{busy?'Preparing PDF…':'Download report'}</button>
    {state.cover && !sample && <p role="status">{issue ? <>{issue} <button onClick={()=>retry(attempt+1)}>Retry satellite observation</button></> : 'Reading dated Sentinel-2 imagery. Download now for the historical assessment, or wait to include the observation.'}</p>}
    {error && <p role="alert">{error}</p>}</header>
    <div className="split"><article>{report.sections.filter(s=>s.lines.length).map(s=><section className="report-section" key={s.heading}><h2>{s.heading}</h2>
    {s.lines.map((line,i)=><p key={i}>{line.replace(/^- /,'')}</p>)}
    {s.heading==='Land-cover composition' && report.bars.length>0 && <figure><figcaption>{report.denominator}</figcaption>{report.bars.map(b=><div className="bar-row" key={b.label}><span>{b.label}</span><strong>{b.percent.toFixed(2)}%</strong><meter aria-label={b.label} min="0" max="100" value={b.percent}/></div>)}</figure>}</section>)}</article>
    <aside><h2>Analysed boundary</h2><LandMap geometry={parcel.geometry} tone={state.result?.traffic_light}/>
    {state.cover && <><p><a href={'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/'+encodeURIComponent(state.cover.tile)}>Source GeoTIFF</a></p><a href={'https://beeindia.gov.in/WriteReadData/RTF1984/RTF-PDF-497b2256ef03c1de_1776061272.pdf#page='+(decisions[state.cover.assessment]?.[4] || 1)}>Read the BEE methodology</a></>}</aside></div></>;
}
