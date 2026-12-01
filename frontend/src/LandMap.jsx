import React,{useEffect,useRef} from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

const colors={green:'#247449',orange:'#bd660c',red:'#b33233',boundary:'#1b6558'};
export default function LandMap({geometry, tone='boundary'}) {
  const node=useRef(null);
  useEffect(()=>{
    const map=L.map(node.current,{scrollWheelZoom:false}).setView([14.3,76],6);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{
      maxZoom:19, attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
    }).addTo(map);
    if(geometry){
      const overlay=L.geoJSON(geometry,{style:{color:colors[tone],weight:3,fillOpacity:.32}}).addTo(map);
      map.fitBounds(overlay.getBounds(),{padding:[28,28],maxZoom:16});
    }
    return ()=>map.remove();
  },[geometry,tone]);
  return <div className="map" ref={node} aria-label="Interactive parcel map"/>;
}
