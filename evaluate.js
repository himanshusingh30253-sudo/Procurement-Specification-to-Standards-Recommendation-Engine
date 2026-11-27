// Evaluation harness: runs the prototype's own scoring code (bis-intelligence.html) against a TF-IDF baseline.
// Usage: node src/evaluate.js <path-to-bis-intelligence.html> results/test_queries.json
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[2],'utf8');
const js=html.split('<script>')[1].split('</script>')[0];
const dummy=new Proxy(function(){},{get:()=>dummy,set:()=>true,apply:()=>dummy});
const ctx={document:dummy,window:{scrollTo(){}},localStorage:{getItem:()=>null,setItem(){}},location:{hash:''},addEventListener(){},console,URL,Blob,confirm(){},alert(){}};
vm.createContext(ctx);vm.runInContext(js+';this.API={analyze,S,tok};',ctx);
const {analyze,S,tok}=ctx.API;
const Q=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
// ---- TF-IDF baseline (cosine similarity over title+keywords+scope) ----
const docs=S.stds.map(x=>({code:x.code,t:tok(x.title+' '+x.kw+' '+x.scope)}));
const N=docs.length,df={};docs.forEach(d=>d.t.forEach(w=>df[w]=(df[w]||0)+1));
const idf=w=>Math.log((N+1)/((df[w]||0)+1))+1;
const vec=t=>{const v={};t.forEach(w=>v[w]=idf(w));return v};
const norm=v=>Math.sqrt(Object.values(v).reduce((a,x)=>a+x*x,0))||1;
docs.forEach(d=>{d.v=vec(d.t);d.n=norm(d.v)});
function tfidf(q){const qv=vec(tok([q.product,q.category,q.app,q.free].join(' '))),qn=norm(qv);
 return docs.map(d=>{let s=0;for(const w in qv)if(d.v[w])s+=qv[w]*d.v[w];return{code:d.code,s:s/(qn*d.n)}}).filter(r=>r.s>0).sort((a,b)=>b.s-a.s||a.code.localeCompare(b.code)).map(r=>r.code)}
// ---- metrics (binary relevance) ----
const recall=(r,rel,k)=>r.slice(0,k).filter(c=>rel.includes(c)).length/rel.length;
const ap=(r,rel)=>{let h=0,s=0;r.forEach((c,i)=>{if(rel.includes(c)){h++;s+=h/(i+1)}});return s/rel.length};
const ndcg=(r,rel,k)=>{let d=0;r.slice(0,k).forEach((c,i)=>{if(rel.includes(c))d+=1/Math.log2(i+2)});let id=0;for(let i=0;i<Math.min(rel.length,k);i++)id+=1/Math.log2(i+2);return d/id};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const KS=[1,3,5];
function evalAll(rankings){const o={MAP:mean(rankings.map((r,i)=>ap(r,Q[i].rel)))};KS.forEach(k=>{o['Recall@'+k]=mean(rankings.map((r,i)=>recall(r,Q[i].rel,k)));o['NDCG@'+k]=mean(rankings.map((r,i)=>ndcg(r,Q[i].rel,k)))});o.meanListLength=mean(rankings.map(r=>r.length));o.precisionAt3=mean(rankings.map((r,i)=>{const t=r.slice(0,3);return t.length?t.filter(c=>Q[i].rel.includes(c)).length/t.length:0}));return o}
const spec=q=>({product:q.product,category:q.category||'',domain:q.domain||'',app:q.app||'',org:'',qty:'',free:q.free||'',material:q.material||'',dims:'',grade:q.grade||'',process:'',perf:'',test:'',quality:'',safety:'',env:'',extra:''});
const ER=Q.map(q=>analyze(spec(q)).results.map(x=>x.code)),BR=Q.map(q=>tfidf(q));
const out={n:Q.length,dbSize:N,engine:evalAll(ER),baseline:evalAll(BR),byType:{},perQuery:Q.map((q,i)=>({id:i+1,type:q.type,product:q.product,relevant:q.rel,engine_top3:ER[i].slice(0,3),tfidf_top3:BR[i].slice(0,3)}))};
[...new Set(Q.map(q=>q.type))].forEach(t=>{const ix=Q.map((q,i)=>q.type==t?i:-1).filter(i=>i>=0);const sub=(R)=>{const sq=ix.map(i=>Q[i]);return{MAP:mean(ix.map(i=>ap(R[i],Q[i].rel))),'Recall@3':mean(ix.map(i=>recall(R[i],Q[i].rel,3))),'NDCG@3':mean(ix.map(i=>ndcg(R[i],Q[i].rel,3)))}};out.byType[t]={n:ix.length,engine:sub(ER),baseline:sub(BR)}});
console.log(JSON.stringify(out,null,1));
