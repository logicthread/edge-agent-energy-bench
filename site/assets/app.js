'use strict';
(() => {
  const data = window.PROJECT_DATA;
  if (!data) return;
  const colors = {lfm:'#16756c', minicpm:'#7d57a8', granite:'#b96232', nemotron:'#738198', qwen:'#3656d4'};
  const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (v, digits=1) => Number(v).toLocaleString('en-US', {maximumFractionDigits:digits,minimumFractionDigits:digits});
  const txt = (x,y,value,cls='tick',anchor='start',extra='') => `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}" ${extra}>${esc(value)}</text>`;
  const line = (x1,y1,x2,y2,extra='class="grid"') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${extra}/>`;
  const svg = (w,h,title,description,body,id) => `<svg viewBox="0 0 ${w} ${h}" role="img" aria-labelledby="${id}-title ${id}-desc"><title id="${id}-title">${esc(title)}</title><desc id="${id}-desc">${esc(description)}</desc>${body}</svg>`;
  function hero() {
    const narrow=window.matchMedia('(max-width:760px)').matches;
    const w=narrow?350:520,h=narrow?310:365,l=narrow?45:51,r=25,t=25,b=63,x=v=>l+v/600*(w-l-r),y=v=>h-b-(v-65)/20*(h-b-t);
    let body='';
    for(const v of [65,70,75,80,85]) body+=line(l,y(v),w-r,y(v))+txt(l-12,y(v)+4,`${v}%`,'tick','end');
    for(const v of [0,200,400,600]) body+=txt(x(v),h-b+24,v,'tick','middle');
    body+=txt((w+l-r)/2,h-12,'Mean energy per task (J)','axis-label','middle');
    body+=txt(l,13,'Tasks passed (%)','axis-label');
    const offsets={lfm:[10,-10],nemotron:[8,22],minicpm:narrow?[-30,38]:[-15,38],granite:[8,-15],qwen:[-13,-15]};
    data.models.forEach(m=>{
      const px=x(m.energy),py=y(m.passes/2),[dx,dy]=offsets[m.id];
      const label=m.id==='minicpm'?'MiniCPM5':m.id==='granite'?'Granite':m.id==='nemotron'?'Nemotron':m.name;
      if(m.id==='minicpm')body+=line(px,py,px+dx,py+dy-12,`stroke="${colors[m.id]}" stroke-width="1" opacity=".5"`);
      body+=`<circle cx="${px}" cy="${py}" r="7" fill="${colors[m.id]}" stroke="white" stroke-width="2"><title>${esc(m.name)}: ${m.passes}/200; ${fmt(m.energy)} J/task</title></circle>`;
      body+=txt(px+dx,py+dy,label,'data-label',m.id==='qwen'?'end':'start');
    });
    document.getElementById('hero-chart').innerHTML=svg(w,h,'Accuracy and energy of five reference models','LFM2.5: 76 percent, 117.4 joules. MiniCPM5: 78.5 percent, 326 joules. Granite: 79 percent, 339 joules. Nemotron: 69 percent, 170 joules. Qwen3: 81 percent, 516 joules.',body,'hero');
  }
  function tables() {
    document.getElementById('baseline-table').innerHTML=data.models.map(m=>`<tr${m.id==='lfm'?' class="baseline-highlight"':''}><td>${esc(m.name)} <span class="model-detail">${esc(m.parameters)}</span></td><td>${m.passes}</td><td>${fmt(m.energy)}</td><td>${fmt(m.latency,2)} s</td><td>${fmt(m.memory,2)} GiB</td><td>${fmt(m.energySuccess)}</td></tr>`).join('');
    document.getElementById('distribution-table').innerHTML=data.distributions.map(m=>`<tr><td>${esc(m.label)}</td>${m.latency.map(v=>`<td>${fmt(v,2)}</td>`).join('')}</tr>`).join('');
  }
  function speculation() {
    const w=780,h=235,l=175,r=110,t=32,b=30,scale=(w-l-r)/1.5;
    let body='';
    const rows=[['Tasks passed',1,'152 / 200',1,'152 / 200'],['Energy / task',1,'117.4 J',154.9563934024268/117.44192323788842,'155.0 J'],['Mean latency',1,'7.87 s',9.949853165149689/7.869626588821411,'9.95 s']];
    rows.forEach((row,i)=>{
      const yy=t+i*68;
      body+=txt(l-16,yy+22,row[0],'data-label','end');
      body+=`<rect x="${l}" y="${yy}" width="${row[1]*scale}" height="15" rx="2" fill="#b7c1d6"/><rect x="${l}" y="${yy+22}" width="${row[3]*scale}" height="15" rx="2" fill="#3656d4"/>`;
      body+=txt(l+row[1]*scale+9,yy+12,row[2],'fine-label')+txt(l+row[3]*scale+9,yy+34,row[4],'fine-label');
    });
    body+=`<rect x="${l}" y="${h-18}" width="10" height="10" fill="#b7c1d6"/>`+txt(l+17,h-9,'Reference','fine-label');
    body+=`<rect x="${l+115}" y="${h-18}" width="10" height="10" fill="#3656d4"/>`+txt(l+132,h-9,'Prompt lookup','fine-label');
    document.getElementById('speculation-chart').innerHTML=svg(w,h,'LFM reference versus prompt lookup','Bars normalized independently to the reference in each row. Passes unchanged at 152 of 200. Energy rises from 117.4 to 155.0 joules, latency from 7.87 to 9.95 seconds.',body,'speculation');
  }
  function memory() {
    const w=780,h=300,l=42,r=15,t=38,b=64,base=h-b,plotH=base-t,xstep=(w-l-r)/4;
    let body='';
    for(const v of [0,2,4,6,8])body+=line(l,base-v/8*plotH,w-r,base-v/8*plotH)+txt(l-10,base-v/8*plotH+4,v,'tick','end');
    const cs=['#b7c1d6','#8a9ee4','#3656d4'];
    data.kvMemory.forEach((m,i)=>{
      const c=l+xstep*(i+.5);
      [m.reference,m.q8,m.q4].forEach((v,j)=>{
        const xx=c-51+j*34,hh=v/8*plotH;
        body+=`<rect x="${xx}" y="${base-hh}" width="27" height="${hh}" rx="2" fill="${cs[j]}"><title>${esc(m.model)} ${['reference','q8','q4'][j]}: ${v} GiB</title></rect>`;
        body+=txt(xx+13.5,base-hh-7,fmt(v,2),'fine-label','middle');
      });
      body+=txt(c-4,base+26,data.models.find(n=>n.id===m.model).name,'tick','middle');
    });
    ['Reference','q8 KV + FA','q4 KV + FA'].forEach((label,j)=>{
      body+=`<rect x="${l+j*170}" y="${h-17}" width="10" height="10" fill="${cs[j]}"/>`+txt(l+17+j*170,h-8,label,'fine-label');
    });
    document.getElementById('memory-chart').innerHTML=svg(w,h,'Process memory with different KV precisions','Qwen reference 7.62 GiB, q8 6.56, q4 6.00. MiniCPM reference 2.29, q8 1.98, q4 1.82. Granite reference 3.52, q8 2.93, q4 2.62. Nemotron reference 4.26, q8 4.14, q4 4.08.',body,'memory');
  }
  function configurations() {
    const mid=document.getElementById('model-select').value,metric=document.getElementById('metric-select').value;
    const model=data.models.find(m=>m.id===mid),rows=data.settings.filter(r=>r.model===mid);
    const labels={energy:'Energy per task',latency:'Mean latency',energySuccess:'Energy per success'};
    const units={energy:'J / task',latency:'s',energySuccess:'J / success'};
    document.getElementById('explorer-heading').textContent=`${model.name} ${model.parameters} · ${labels[metric].toLowerCase()}`;
    const narrow=window.matchMedia('(max-width:760px)').matches;
    if(narrow){
      const w=350,h=rows.length*57+40,l=0,r=62,scale=(w-l-r)/(Math.max(...rows.map(r=>r[metric]))*1.05);
      const baseline=rows.find(r=>r.setting==='reference')[metric];
      let body='';
      rows.forEach((row,i)=>{
        const yy=18+i*57;
        body+=txt(l,yy,row.label,'data-label');
        body+=`<rect x="${l}" y="${yy+9}" width="${row[metric]*scale}" height="20" rx="2" fill="${row.setting==='reference'?'#aebbd5':'#3656d4'}"/>`;
        body+=txt(l+row[metric]*scale+7,yy+25,fmt(row[metric],metric==='latency'?1:0),'bar-value');
      });
      document.getElementById('configuration-chart').innerHTML=svg(w,h,`${model.name} ${labels[metric]}`,`All 12 settings; reference ${fmt(baseline)} ${units[metric]}.`,body,'configs');
      document.getElementById('explorer-caption').textContent=`Reference: ${fmt(baseline)} ${units[metric]}. Values are transcribed from the final presentation; these summaries do not establish repeated-run significance.`;
      return;
    }
    const w=800,h=rows.length*35+60,l=243,r=90,t=18,b=28,max=Math.max(...rows.map(r=>r[metric]))*1.1,scale=(w-l-r)/max;
    const baseline=rows.find(r=>r.setting==='reference')[metric];
    let body='';
    for(let k=0;k<=4;k++){
      const v=max*k/4,xx=l+v*scale;
      body+=line(xx,t-5,xx,h-b)+txt(xx,h-9,fmt(v,metric==='latency'?1:0),'tick','middle');
    }
    rows.forEach((row,i)=>{
      const yy=t+i*35;
      body+=txt(l-14,yy+17,row.label,'tick','end');
      body+=`<rect x="${l}" y="${yy}" width="${row[metric]*scale}" height="23" rx="2" fill="${row.setting==='reference'?'#aebbd5':'#3656d4'}" opacity="${row.setting==='reference'?1:.84}"><title>${esc(row.label)}: ${fmt(row[metric])} ${units[metric]}${row.passes!==undefined?`; ${row.passes}/200 passed`:''}</title></rect>`;
      body+=txt(l+row[metric]*scale+8,yy+17,fmt(row[metric],metric==='latency'?1:0),'bar-value');
    });
    body+=line(l+baseline*scale,t-6,l+baseline*scale,h-b,'stroke="#172232" stroke-width="1.2" stroke-dasharray="4 4" opacity=".65"');
    document.getElementById('configuration-chart').innerHTML=svg(w,h,`${model.name} ${labels[metric]}`,`All 12 configurations reported in the final deck. The dashed line marks the reference: ${fmt(baseline)} ${units[metric]}.`,body,'configs');
    document.getElementById('explorer-caption').textContent=`Dashed line: reference (${fmt(baseline)} ${units[metric]}). Values are transcribed from the final presentation. These summaries do not establish a global optimum or repeated-run significance.`;
  }
  function presentations() {
    document.getElementById('presentation-links').innerHTML=data.presentations.map((p,i)=>
      `<details class="presentation-deck"${i===0?' open':''}>
        <summary><span class="deck-heading">${esc(p.title)}</span><span class="deck-description">${esc(p.description)}</span><span class="deck-toggle" aria-hidden="true">View slides</span></summary>
        <div class="deck-content">
          <iframe class="presentation-frame" src="${esc(p.embedUrl)}" title="${esc(p.title)} presentation viewer" loading="lazy" allow="fullscreen" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe>
          <p class="deck-fallback"><a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Open ${esc(p.title)} on Google Drive</a><span>Use the original link if the embedded viewer is unavailable.</span></p>
        </div>
      </details>`
    ).join('');
  }

  hero(); tables(); speculation(); memory(); configurations(); presentations();
  document.getElementById('reliability-grid').innerHTML=Array.from({length:50},(_,i)=>`<span${i<9?' class="pass"':''} aria-hidden="true"></span>`).join('');
  document.getElementById('model-select').addEventListener('change',configurations);
  document.getElementById('metric-select').addEventListener('change',configurations);
  let resizeFrame; window.addEventListener('resize',()=>{cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{hero();configurations();});});
  if('IntersectionObserver' in window){
    const observer=new IntersectionObserver(entries=>entries.forEach(entry=>{
      if(!entry.isIntersecting)return;
      document.querySelectorAll('.article-nav a').forEach(a=>a.classList.toggle('active',a.hash===`#${entry.target.id}`));
    }),{rootMargin:'-10% 0px -65% 0px'});
    document.querySelectorAll('article>section[id]').forEach(s=>observer.observe(s));
  }
})();
