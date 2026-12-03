import React,{useEffect,useRef} from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

const colors={green:'--success',orange:'--warning',red:'--error',boundary:'--accent'};
export default function LandMap({geometry, tone='boundary'}) {
  const node=useRef(null);
  const mapRef=useRef(null);
  useEffect(()=>{
    const map=L.map(node.current,{scrollWheelZoom:false}).setView([14.3,76],6);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{
      maxZoom:19, attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
    }).addTo(map);
    mapRef.current=map;
    return ()=>map.remove();
  },[]);
  useEffect(()=>{
    const map=mapRef.current;
    if(geometry){
      const overlay=L.geoJSON(geometry,{style:{color:getComputedStyle(node.current).getPropertyValue(colors[tone]).trim(),weight:3,fillOpacity:.32}}).addTo(map);
      map.fitBounds(overlay.getBounds(),{padding:[28,28],maxZoom:16});
      return ()=>overlay.remove();
    }
    map.setView([14.3,76],6);
  },[geometry,tone]);
  return <div className="map" ref={node} aria-label="Interactive parcel map"/>;
}
