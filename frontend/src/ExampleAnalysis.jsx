import React from 'react';
import {Link} from 'react-router-dom';
import LandMap from './LandMap';
import parcel from './example.json';

// Valid pixel centres inside the bundled example polygon, counted from the Map band.
const counts = [['Tree cover', 14149], ['Grassland', 243], ['Built-up land', 8]];
const total = counts.reduce((sum, [, count]) => sum + count, 0);
const tile = 'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E075_Map.tif';

export default function ExampleAnalysis() {
  return <>
    <header className="intro">
      <div className="kicker">Saved example · Karnataka</div>
      <h1>Parcel land cover</h1>
      <Link to="/land">Back to land check</Link>
    </header>
    <div className="split">
      <section className="panel">
        <h2>98.3% tree cover in 2021</h2>
        <p>ESA WorldCover classified 14,149 of the 14,400 mapped pixels inside this example boundary as tree cover.</p>
        <ul>{counts.map(([name, count]) => <li key={name}>
          {name} · {count.toLocaleString('en-IN')} pixels ({(100 * count / total).toFixed(2)}%)
        </li>)}</ul>
        <h2>Eligibility needs further evidence</h2>
        <p>Review the parcel’s land-use history and current vegetation before assessing an afforestation project. This 2021 snapshot alone cannot establish CCTS eligibility.</p>
        <p>Source: ESA WorldCover 2021 v200, 10 m, containing modified Copernicus Sentinel data. <a href={tile}>Download source GeoTIFF</a></p>
      </section>
      <section className="panel">
        <h2>Analysed boundary</h2>
        <LandMap geometry={parcel.geometry}/>
        <p>The outline marks the area used for the pixel count.</p>
      </section>
    </div>
  </>;
}
