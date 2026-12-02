import React from 'react';
import {Link,useParams} from 'react-router-dom';
import ApplicationAdvice from './ApplicationAdvice';
import LandMap from './LandMap';
import {examples} from './examples';

const tile = 'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E075_Map.tif';

export default function ExampleAnalysis() {
  const {exampleId = 'tree-cover'} = useParams();
  const example = examples.find(item => item.id === exampleId);
  if (!example) return <section className="panel"><h1>Unknown example</h1><Link to="/land">Choose an example parcel</Link></section>;
  const {parcel, counts, assessment} = example;
  const total = counts.reduce((sum, [, count]) => sum + count, 0);
  const [label, count] = counts[0];
  return <>
    <header className="intro">
      <div className="kicker">Saved example · Karnataka</div>
      <h1>{example.label}</h1>
      <Link to="/land">Back to land check</Link>
    </header>
    <div className="split">
      <section className="panel">
        <ApplicationAdvice kind={assessment}/>
        <h3>Land-cover evidence</h3><p>{(100 * count / total).toFixed(1)}% {label.toLowerCase()} in 2021</p>
        <p>ESA WorldCover classified {count.toLocaleString()} of the {total.toLocaleString()} mapped pixels inside this illustrative boundary as {label.toLowerCase()}.</p>
        <ul>{counts.map(([name, count]) => <li key={name}>
          {name} · {count.toLocaleString('en-IN')} pixels ({(100 * count / total).toFixed(2)}%)
        </li>)}</ul>
        <p>Source: ESA WorldCover 2021 v200, 10 m, containing modified Copernicus Sentinel data. <a href={tile}>Download source GeoTIFF</a></p>
      </section>
      <section className="panel">
        <h2>Analysed boundary</h2>
        <LandMap geometry={parcel.geometry}/>
        <p>The outline marks the area used for the pixel count.</p>
        <a href={'data:application/geo+json;charset=utf-8,'+encodeURIComponent(JSON.stringify(parcel,null,2))} download={example.id+'.geojson'}>Download parcel GeoJSON</a>
      </section>
    </div>
  </>;
}
