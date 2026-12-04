import React,{useState} from 'react';
import {createRoot} from 'react-dom/client';
import {BrowserRouter,Link,NavLink,Route,Routes,useLocation} from 'react-router-dom';
import {Layers3,ShieldCheck} from 'lucide-react';
import Terrain from './Terrain';
import ExampleAnalysis from './ExampleAnalysis';
import Chat from './Chat';
import About from './About';
import {CheckLand,Results} from './Land';
import './style.css';

const steps = [
  ['Enter GeoJSON', 'Paste your parcel boundary or choose a sample from Karnataka.'],
  ['Land-cover analysis', 'Review satellite observations and the land cover within your boundary.'],
  ['Methodology screen', 'Explore preliminary findings against the forestry methodology.'],
  ['Download report', 'Review the evidence and download your screening report.'],
];

function Home() {
  return <div className="landing">
    <section className="hero">
      <div className="hero-copy">
        <p className="kicker">A Karnataka land-screening initiative</p>
        <h1>Carbon<span>S</span>cope</h1>
        <p className="tagline">See the potential beneath your land.</p>
        <p className="hero-intro">Explore whether your land may be suitable for an afforestation or reforestation carbon project under India’s Carbon Credit Trading Scheme.</p>
        <p className="hero-intro">Satellite insights. Land-cover analysis. Methodology-guided screening.</p>
        <div className="hero-actions">
          <Link className="primary" to="/land">Check yours now</Link>
          <Link to="/chat">Ask questions</Link>
        </div>
      </div>
      <Terrain/>
    </section>
    <ol className="flow" id="flow" aria-label="How screening works" tabIndex={-1}>
      {steps.map(([title, description], index) => <li key={title}>
        <div className="step-top" aria-hidden="true"><span>0{index + 1}</span></div>
        <h2>{title}</h2><p>{description}</p>
      </li>)}
    </ol>
  </div>;
}
function App(){
  const {pathname} = useLocation();
  const home = pathname === '/';
  const [text,setText]=useState(''),[messages,setMessages]=useState([]);
  return <div className={home ? "site home" : "site"}><a className="skip" href="#content">Skip to content</a><header className="top"><div className="bar"><Link className="brand" to="/">Carbon<span>S</span>cope</Link><nav aria-label="Main navigation">{home ? <Link to="/about">About</Link> : [['/','Overview'],['/land','Land check'],['/chat','Ask questions'],['/about','About']].map(([to,name])=><NavLink key={to} to={to} end>{name}</NavLink>)}</nav></div></header>
  <main id="content" tabIndex={-1}><Routes><Route path="/results/example/:exampleId?" element={<ExampleAnalysis/>}/><Route path="/" element={<Home/>}/><Route path="/chat" element={<Chat messages={messages} setMessages={setMessages}/>}/><Route path="/land" element={<CheckLand text={text} setText={setText}/>}/><Route path="/results" element={<Results/>}/><Route path="/about" element={<About/>}/><Route path="*" element={<p>Page unavailable. <Link to="/">Return to overview</Link></p>}/></Routes>
  <aside className="notice"><ShieldCheck size={21}/><div><strong>Pre-screening only</strong><p>CarbonScope provides preliminary guidance. Official CCTS validation and certification require a separate assessment.</p></div></aside></main><footer><Layers3 size={16}/> CarbonScope <span>Karnataka forestry pilot</span></footer></div>;
}
createRoot(document.getElementById('root')).render(<BrowserRouter><App/></BrowserRouter>);
