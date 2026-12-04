import React from 'react';
import {Link} from 'react-router-dom';
import {ArrowRight} from 'lucide-react';
import {sourceUrl} from './api';
import './about.css';

const documents = [
  ['BM FR05.001', 'Afforestation and reforestation of degraded mangrove habitats',
    'The assistant uses this methodology to answer questions about restoring tree cover in degraded mangrove habitats.',
    'BM FR05.001 [Afforestation and reforestation of degraded mangrove habitats].pdf'],
  ['BM FR05.002', 'Afforestation and reforestation of lands except wetlands',
    'The parcel screen draws on this methodology to flag conditions that need investigating, including signs of wetland cover. The assistant can show the relevant passages.',
    'BM FR05.002 [Afforestation and reforestation of lands except wetlands].pdf'],
  ['CCTS procedure', 'Detailed Procedure for Offset Mechanism',
    'The assistant uses this document for questions about how a project moves from design and registration to monitoring, verification and credit issuance.',
    'Detailed Procedure for Offset Mechanism_CCTS.pdf'],
];

function Workflow({title, steps, to, action, children}) {
  return <article className="about-workflow">
    <h3>{title}</h3>
    <ol>{steps.map(([label, detail], index) => <li key={label}>
      {index > 0 && <ArrowRight className="flow-arrow" size={18} aria-hidden="true"/>}
      <strong>{label}</strong><span>{detail}</span>
    </li>)}</ol>
    {children}<Link to={to}>{action}</Link>
  </article>;
}

export default function About() {
  return <article className="about-page">
    <header className="intro"><div className="kicker">Karnataka forestry pilot</div><h1>About CarbonScope</h1></header>
    <section>
      <h2>India’s Carbon Credit Trading Scheme</h2>
      <p>India introduced the Carbon Credit Trading Scheme (CCTS) on 28 June 2023 and amended it on 19 December 2023. It puts a price on greenhouse gas emissions by allowing carbon credit certificates to be traded. One certificate represents one tonne of carbon dioxide equivalent.</p>
      <p>Under the <strong>compliance mechanism</strong>, businesses covered by the scheme can earn certificates by bringing emissions per unit of output below their target. Those that miss their target must obtain certificates to cover the shortfall.</p>
      <p>The <strong>offset mechanism</strong> is the part relevant to CarbonScope. A forestry project uses an approved methodology to estimate what would happen on the land without the project, then monitors how much additional carbon the trees store. Independent verification is part of the process before credits can be issued.</p>
      <a href="https://www.pib.gov.in/PressReleasePage.aspx?PRID=2082528">Read the Ministry of Power’s scheme overview</a>
    </section>
    <section>
      <h2>Where CarbonScope fits</h2>
      <p>Before a landholder spends time preparing an application, there are practical questions to answer. Does part of the parcel appear to be wetland? Is there already tree cover? Which conditions require records or a site visit?</p>
      <p>CarbonScope brings a Karnataka parcel map, preliminary BM FR05.002 checks and a searchable methodology library into one place. Landholders can see what the satellite data suggests, read the underlying rules and decide what evidence to gather next. Formal eligibility is assessed separately.</p>
      <aside className="about-finding"><p>A 2024 international study reviewed evidence covering <strong>2,346 carbon-crediting projects</strong>. The authors estimated that <strong>less than 16%</strong> of the credits assessed represented actual emissions reductions. Their finding concerns the climate impact of issued credits.</p>
        <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11564741/">Read the study in Nature Communications</a></aside>
    </section>
    <section>
      <h2>How CarbonScope works</h2>
      <div className="about-workflows">
        <Workflow title="Parcel screening" to="/land" action="Check your land" steps={[
          ['Validate the polygon', 'Leaflet previews the GeoJSON ring. On submission, the screening API checks the geometry and calculates the parcel area.'],
          ['Sample Sentinel-2', 'Google Earth Engine samples points inside the boundary and derives monthly vegetation (NDVI) and water (NDWI) indices.'],
          ['Classify land cover', 'A random forest trained on ESA WorldCover labels predicts a class for each usable point. Class counts become parcel-level fractions.'],
          ['Apply screening rules', 'Selected BM FR05.002 checks use those fractions to flag wetland indicators, existing tree cover and evidence that needs field review. The results feed a provisional score and PDF report.'],
        ]}>
          <p className="workflow-note"><strong>Historical fallback</strong> If the screening API returns HTTP 503, the app requests pixel counts from the 2021 WorldCover raster and reports historical land-cover shares where tiles are available.</p>
        </Workflow>
        <Workflow title="Methodology questions · Retrieval-augmented generation" to="/chat" action="Ask a question" steps={[
          ['Index the documents offline', 'Split each official PDF page into overlapping passages. Store each passage’s embedding, filename and page number in ChromaDB.'],
          ['Retrieve and filter', 'At query time, embed the question and rank the nearest passages by cosine similarity. Keep the top matches that meet the minimum score.'],
          ['Generate a cited answer', 'Send the question, retained passages and recent chat history to the language model. Numbered citations link the answer to the original PDF pages.'],
        ]}>
          <p className="workflow-note"><strong>Empty retrieval</strong> If no passage meets the threshold, the API skips the model call and returns an insufficient-evidence response with an empty source list.</p>
        </Workflow>
      </div>
    </section>
    <section>
      <h2>The documents behind the screen</h2>
      <p>These Bureau of Energy Efficiency documents form CarbonScope’s evidence library.</p>
      <dl className="about-documents">{documents.map(([code, title, description, filename]) =>
        <div key={code}><dt>{code}</dt><dd><a href={sourceUrl({source_file:filename,page:1})}>{title} (PDF)</a><p>{description}</p></dd></div>
      )}</dl>
    </section>
    <section>
      <h2>Our team</h2>
      <p>We built CarbonScope as our fifth-semester Computer Science and Engineering (CSE) mini project.</p>
      <ul className="about-team">{['Advaith Badam','Gunjan Sharma','Lahari SR Gupta','Sushant Singh'].map(name => <li key={name}>{name}</li>)}</ul>
    </section>
    <section>
      <h2>Alignment with the Sustainable Development Goals</h2>
      <h3>SDG 13 · Climate Action</h3><p>By connecting a proposed forestry project to its methodology, CarbonScope helps landholders understand the evidence they would need to support a carbon removal claim.</p>
      <h3>SDG 15 · Life on Land</h3><p>Seeing existing tree cover and potential wetlands on a parcel gives landholders a reason to investigate the habitat before planning where to plant.</p>
    </section>
  </article>;
}
