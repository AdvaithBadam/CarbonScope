import React, {useEffect, useRef} from 'react';

// Illustrative shaded relief for the home screen; never used as parcel evidence.
function elevation(x, y) {
  const bend = Math.sin(y * .009 + x * .004) * 47 + Math.sin(x * .017 - y * .011) * 17;
  return 48 * Math.sin((x + .61 * y + bend) * .018)
    + 24 * Math.sin((x - y + bend) * .027) + 10 * Math.cos((x + y + bend) * .061)
    + 3 * Math.sin(x * .121 + y * .065);
}
export default function Terrain() {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current, ctx = canvas.getContext('2d');
    const {width:w,height:h} = canvas, im = ctx.createImageData(w,h);
    for (let y=0; y<h; y++) for (let x=0; x<w; x++) {
      const z = elevation(x,y), slope = elevation(x+1,y+1)-z;
      const contour = Math.max(0, 1 - Math.abs(z / 5 - Math.round(z / 5)) * 6);
      const grain = ((x * 109 + y * 271 + x*y*17) % 19)/4;
      const shade = z*.19 + slope*6 - contour*21 + grain;
      const i = (y*w+x)*4;
      im.data[i]=135+shade; im.data[i+1]=157+shade; im.data[i+2]=118+shade; im.data[i+3]=255;
    }
    ctx.putImageData(im,0,0);
    ctx.strokeStyle='rgba(242,248,224,.22)'; ctx.lineWidth=1;
    for(let x=0;x<w;x+=75){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke();}
    for(let y=0;y<h;y+=75){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();}
    const parcel=[[265,91],[355,68],[414,113],[386,182],[308,211],[242,159]];
    ctx.beginPath();parcel.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
    const tokens=getComputedStyle(canvas);ctx.fillStyle=tokens.getPropertyValue('--action');ctx.globalAlpha=.45;ctx.fill();ctx.globalAlpha=1;ctx.strokeStyle=tokens.getPropertyValue('--surface');ctx.lineWidth=3;ctx.stroke();
    for(const [x,y] of parcel){ctx.fillStyle=tokens.getPropertyValue('--accent');ctx.fillRect(x-3,y-3,6,6);}
  },[]);
  return <figure className="terrain"><canvas ref={ref} width="620" height="280" aria-hidden="true"/><figcaption>Illustrative parcel boundary</figcaption></figure>;
}
