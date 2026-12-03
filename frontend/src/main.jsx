import React,{useState} from 'react';
import {createRoot} from 'react-dom/client';
import {BrowserRouter,Link,NavLink,Route,Routes} from 'react-router-dom';
import {Layers3,MapPin,MessagesSquare,ShieldCheck,BookOpen} from 'lucide-react';
import Terrain from './Terrain';
import ExampleAnalysis from './ExampleAnalysis';
import Chat from './Chat';
import {CheckLand,Results} from './Land';
import './style.css';

function Home(){
  return <><section className="hero"><div><div className="kicker"><MapPin size={15}/> Karnataka pilot</div><h1>Screen your land</h1><p>Explore your land’s potential for a forestry carbon project under India’s Carbon Credit Trading Scheme.</p><Link className="primary hero-action" to="/land">Check your land</Link></div><Terrain/></section>
    <div className="workspace-links"><Link to="/chat"><MessagesSquare size={20}/> Ask about the methodology</Link><Link to="/about"><BookOpen size={20}/> About the Karnataka pilot</Link></div></>;
}
function About(){return <><header className="intro"><div className="kicker">Karnataka pilot</div><h1>What is CarbonScope?</h1></header><section className="panel reading"><h2>Climate action starts with a parcel</h2><p>CarbonScope helps landowners explore whether a forestry project merits further investigation. The Karnataka land screen uses satellite observations and selected BM FR05.002 checks to describe land cover, flag concerns and identify missing evidence.</p><h2>Read the evidence</h2><p>The document assistant retrieves passages from the CCTS Detailed Procedure and the BM FR05.001 and BM FR05.002 forestry methodologies. Open the cited pages to read the source in context.</p><h2>The team</h2><p>Advaith, Gunjan, Lahari and Sushant built CarbonScope as a college project aligned with SDG 13 (Climate Action) and SDG 15 (Life on Land).</p><Link to="/land">Check your land</Link></section></>;}
function App(){
  const [text,setText]=useState(''),[messages,setMessages]=useState([]);
  return <><a className="skip" href="#content">Skip to content</a><header className="top"><div className="bar"><Link className="brand" to="/"><span><Layers3 size={23}/></span>CarbonScope</Link><nav aria-label="Main navigation">{[['/','Overview'],['/land','Land check'],['/chat','Ask questions'],['/about','About']].map(([to,name])=><NavLink key={to} to={to} end>{name}</NavLink>)}</nav></div></header>
  <main id="content" tabIndex={-1}><Routes><Route path="/results/example/:exampleId?" element={<ExampleAnalysis/>}/><Route path="/" element={<Home/>}/><Route path="/chat" element={<Chat messages={messages} setMessages={setMessages}/>}/><Route path="/land" element={<CheckLand text={text} setText={setText}/>}/><Route path="/results" element={<Results/>}/><Route path="/about" element={<About/>}/><Route path="*" element={<p>Page unavailable. <Link to="/">Return to overview</Link></p>}/></Routes>
  <aside className="notice"><ShieldCheck size={21}/><div><strong>Pre-screening only</strong><p>CarbonScope provides preliminary guidance. Official CCTS validation and certification require a separate assessment.</p></div></aside></main><footer><Layers3 size={16}/> CarbonScope <span>Karnataka forestry pilot</span></footer></>;
}
createRoot(document.getElementById('root')).render(<BrowserRouter><App/></BrowserRouter>);
