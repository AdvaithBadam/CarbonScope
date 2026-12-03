import React,{useEffect,useRef,useState} from 'react';
import {BookOpen,Send} from 'lucide-react';
import {post,sourceUrl} from './api';

const suggested='Which methodology covers afforestation on land other than wetlands?';
function Answer({message}){
  const sources=message.sources||[];
  return <>{message.grounded===false && <p>Insufficient evidence in the methodology library.</p>}{message.content.split(/(\[\d+\]|\*\*[^*]+\*\*)/g).map((part,i)=>{
    if(part.startsWith('**'))return <strong key={i}>{part.slice(2,-2)}</strong>;
    const source=sources.find(s=>'['+s.n+']'===part);
    return source?<a key={i} href={sourceUrl(source)} target="_blank" rel="noreferrer">{part}</a>:part;
  })}
  {sources.length>0&&<details><summary>Source passages ({sources.length})</summary>{sources.map(s=><p key={s.n}><a href={sourceUrl(s)} target="_blank" rel="noreferrer">[{s.n}] {s.source_file} · p. {s.page}</a><br/>{s.preview}</p>)}</details>}</>;
}
export default function Chat({messages,setMessages}){
  const [draft,setDraft]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const [pending,setPending]=useState('');
  const end=useRef(null),active=useRef(true);
  useEffect(()=>{active.current=true;return()=>{active.current=false;};},[]);
  useEffect(()=>{if(messages.length||busy)end.current?.scrollIntoView({block:'nearest'});},[messages,busy]);
  async function send(question){
    question=question.trim();if(!question||busy)return;
    const history=messages.map(({role,content})=>({role,content}));
    setBusy(true);setDraft('');setError('');
    setPending(question);
    try{
      const data=await post('/chat',{question,history});
      if(active.current)setMessages([...messages,{role:'user',content:question},{role:'assistant',content:data.answer,sources:data.sources,grounded:data.grounded}]);
    }catch(e){if(active.current){setDraft(question);setError(e.message);}}
    finally{if(active.current){setBusy(false);setPending('');}}
  }
  return <><header className="intro"><div className="kicker">Methodology library</div><h1>Ask questions</h1><p>Explore the CCTS procedure and forestry methodologies with page citations.</p></header>
    <section className="panel chat"><div className="thread" aria-live="polite">{messages.length===0&&!busy&&<div className="empty"><BookOpen size={34}/><h2>Ask about the CCTS documents</h2><p>Try a question from the Karnataka forestry pilot.</p><button onClick={()=>send(suggested)}>{suggested}</button></div>}
    {messages.map((m,i)=><article className={'bubble '+m.role} key={i}><b>{m.role==='user'?'You':'CarbonScope'}</b><div>{m.role==='user'?m.content:<Answer message={m}/>}</div></article>)}{busy&&<><article className="bubble user"><b>You</b><div>{pending}</div></article><p role="status">Searching the documents…</p></>}<div ref={end}/></div>
    {error&&<p role="alert" className="error">{error}</p>}<form className="composer" onSubmit={e=>{e.preventDefault();send(draft);}}><input aria-label="Your CCTS question" placeholder="Ask a methodology question…" value={draft} onChange={e=>setDraft(e.target.value)}/><button className="primary" disabled={busy||!draft.trim()}><Send size={17}/> Send</button></form></section></>;
}
