import React,{useEffect,useMemo,useRef} from 'react';

export default function Inspection({geometry,stage}){
  const dialog=useRef(null);
  useEffect(()=>{
    const node=dialog.current;
    node.showModal();
    return ()=>node.close();
  },[]);
  const points=useMemo(()=>{
    const ring=geometry.coordinates[0];
    const [west,south,east,north]=ring.reduce(([w,s,e,n],[x,y])=>
      [Math.min(w,x),Math.min(s,y),Math.max(e,x),Math.max(n,y)],
      [Infinity,Infinity,-Infinity,-Infinity]);
    const scale=135/Math.max(east-west,north-south,Number.EPSILON);
    return ring.map(([x,y])=>{
      const u=(x-(west+east)/2)*scale,v=(y-(north+south)/2)*scale;
      return [125+.85*u+.55*v,85+.35*u-.58*v].join(',');
    }).join(' ');
  },[geometry]);
  return <dialog ref={dialog} className="inspection" aria-labelledby="inspect-title" onCancel={e=>e.preventDefault()}>
    <div><svg viewBox="0 0 250 180" width="250" aria-hidden="true"><defs><clipPath id="parcel-clip"><polygon points={points}/></clipPath></defs>
    <g className="parcel-motion"><polygon points={points} transform="translate(0 9)" fill="var(--action)"/>
    <polygon points={points} fill="var(--wash)" stroke="var(--action)" strokeWidth="2"/>
    <g clipPath="url(#parcel-clip)">{Array.from({length:12},(_,i)=><path key={i} d={`M0 ${i*16} q100 -50 250 -12`} fill="none" stroke="var(--border)"/>)}
    <path className="scan-line" d="M0 0 L60 180" stroke="var(--accent)" strokeWidth="5"/></g></g></svg>
    <h2 id="inspect-title">Examining your parcel</h2><p role="status">{stage}</p></div></dialog>;
}
