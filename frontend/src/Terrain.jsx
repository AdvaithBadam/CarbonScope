import React from 'react';

const boundary = 'M102 245 L204 116 L365 82 L503 171 L548 327 L429 466 L247 505 L93 407 L61 300 Z';

export default function Terrain() {
  return <figure className="parcel">
    <svg viewBox="0 0 620 600" aria-hidden="true">
      <path className="parcel-outline" d={boundary} pathLength="1"/>
      <g className="trace-point">
        <animateMotion path={boundary} dur="6.2s" calcMode="linear" fill="freeze"/>
        <circle r="17" fill="var(--action)" opacity=".28"/>
        <circle r="6" fill="#fff1b0"/>
      </g>
    </svg>
    <figcaption>Illustrative parcel boundary · Karnataka</figcaption>
  </figure>;
}
