'use strict';

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = n => new Intl.NumberFormat('es-ES', {maximumFractionDigits:0, useGrouping:'always'}).format(n ?? 0);
const decimal = n => new Intl.NumberFormat('es-ES', {maximumFractionDigits:1}).format(n ?? 0);
const compact = n => new Intl.NumberFormat('es-ES', {notation:'compact',maximumFractionDigits:1}).format(n);
const traitNames = {openness:'Apertura',conscientiousness:'Responsabilidad',extraversion:'Extraversión',agreeableness:'Amabilidad',neuroticism:'Neuroticismo'};
const traitDescriptions = {openness:'Interés por nuevas ideas, experiencias e imaginación.',conscientiousness:'Organización, constancia y orientación a objetivos.',extraversion:'Sociabilidad, actividad y expresión hacia los demás.',agreeableness:'Cooperación, confianza y consideración por los demás.',neuroticism:'Tendencia a experimentar emociones negativas o inestabilidad emocional.'};
const icons = {
  posts:'<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h5"/>',
  authors:'<circle cx="9" cy="8" r="3"/><path d="M3 21v-3a6 6 0 0 1 12 0v3M16 5a3 3 0 0 1 0 6m2 4a5 5 0 0 1 3 5"/>',
  chart:'<path d="M4 3v17h17M9 15v-4m5 4V6m5 9v-7"/>',
  bookmark:'<path d="M6 4h12v17l-6-4-6 4z"/>',
  database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
  search:'<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
  download:'<path d="M12 3v12m-4-4 4 4 4-4M4 15v5h16v-5"/>',
  help:'<circle cx="12" cy="12" r="9"/><path d="M9 9a3 3 0 0 1 6 0c0 2-3 2-3 4m0 3v.5"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 10v7m0-10v.5"/>',
  close:'<path d="m6 6 12 12M6 18 18 6"/>',
  text:'<path d="M4 6h16M4 10h16M4 14h10M4 18h7"/>',
};
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] || icons.posts}</svg>`;
$$('[data-icon]').forEach(el => el.innerHTML = icon(el.dataset.icon));

function loadSaved(){try{return JSON.parse(localStorage.getItem('entre-lineas-saved') || '[]').filter(Number.isInteger).slice(0,500);}catch{return [];}}
const state = {view:'posts',page:0,total:0,stats:null,saved:new Set(loadSaved()),comparison:[],posts:new Map(),authors:new Map(),request:0,modalRequest:0,customRange:null};
let debounce, searchController, lastFocus, toastTimer;
const PER_PAGE = 20;

async function api(path, params={}, signal){
  const response = await fetch(`/api/${path}?${new URLSearchParams(params)}`,{signal});
  const data = await response.json();
  if(!response.ok) throw new Error(data.error || 'No se pudo leer el corpus. Comprueba que el servidor sigue abierto.');
  return data;
}
function toast(message){$('#toast').textContent=message;$('#toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('#toast').hidden=true,3200);}
function badge(split){return `<span class="badge ${esc(split)}">${split==='train'?'Train':split==='test'?'Test':'Sin conjunto'}</span>`;}
function initials(user){return esc(user.replace(/^\W+/,'').slice(0,2).toUpperCase());}
function avatar(user,split){return `<span class="avatar ${esc(split)}" aria-hidden="true">${initials(user)}</span>`;}
function highlight(text){
  const q=$('#search').value.trim();
  const tokens=[...new Set((q.match(/[\p{L}\p{N}_]+/gu)||[]).slice(0,20))];
  if(!tokens.length || state.view==='authors') return esc(text);
  // Normalize only for locating highlights; keep the exact original text in the DOM.
  let folded='', positions=[];
  Array.from(text).forEach((char)=>{const start=positions.length?positions[positions.length-1].end:0;const lower=char.normalize('NFD').replace(/\p{M}/gu,'').toLowerCase();for(let j=0;j<lower.length;j++){folded+=lower[j];positions.push({start,end:start+char.length});}});
  const ranges=[];
  for(const token of tokens){const t=token.normalize('NFD').replace(/\p{M}/gu,'').toLowerCase();let index=folded.indexOf(t);while(index>=0 && ranges.length<300){if(positions[index] && positions[index+t.length-1]) ranges.push([positions[index].start,positions[index+t.length-1].end]);index=folded.indexOf(t,index+t.length);}}
  ranges.sort((a,b)=>a[0]-b[0]);let end=0,out='';
  for(const [start,stop] of ranges){if(start<end)continue;out+=esc(text.slice(end,start))+`<mark>${esc(text.slice(start,stop))}</mark>`;end=stop;}
  return out+esc(text.slice(end));
}
function traitRows(a){return Object.entries(traitNames).map(([key,label])=>`<div class="trait-row"><span class="trait-label">${label}</span><div class="trait-track"><div class="trait-fill" style="width:${a[key]??0}%"></div></div><span class="trait-value">${a[key]===null||a[key]===undefined?'—':decimal(a[key])}</span></div>`).join('');}
function saveButton(id){const saved=state.saved.has(id);return `<button class="icon-button ${saved?'saved':''}" data-save="${id}" title="${saved?'Quitar de guardados':'Guardar post'}" aria-label="${saved?'Quitar de guardados':'Guardar post'}" aria-pressed="${saved}">${icon('bookmark')}</button>`;}
function postCard(p){
    state.posts.set(p.id,p);
  return `<article class="post-card"><header class="card-top">${avatar(p.username,p.split)}<div class="card-top-text"><button class="author-link" data-author="${esc(p.username)}">${esc(p.username)}</button><div class="tiny-meta">POST ${num(p.id)}</div></div>${badge(p.split)}</header><div class="post-text post-preview" lang="en">${highlight(p.body)}</div><footer class="card-footer"><span>${num(p.words)} palabras <span aria-hidden="true">·</span> ${num(p.chars)} car.</span><div class="card-actions">${saveButton(p.id)}<button class="read-button" data-read="${p.id}">Leer completo</button></div></footer></article>`;
}
function authorCard(a){
  state.authors.set(a.username,a);
  const selected=state.comparison.includes(a.username);
  const hasTraits=Object.keys(traitNames).some(k=>a[k]!==null);
  return `<article class="author-card"><header class="card-top">${avatar(a.username,a.split)}<div class="card-top-text"><button class="author-link" data-author="${esc(a.username)}">${esc(a.username)}</button><div class="tiny-meta">${num(a.posts)} posts · ${num(a.words)} palabras</div></div>${badge(a.split)}</header>${hasTraits?traitRows(a):'<div class="no-traits">Sin etiquetas de personalidad.<br>No equivale a un valor de cero.</div>'}<footer class="author-card-footer"><button class="read-button" data-author="${esc(a.username)}">Ver perfil y posts</button><button class="compare-toggle ${selected?'selected':''}" data-compare="${esc(a.username)}" aria-pressed="${selected}">${selected?'Seleccionado':'Comparar'}</button></footer></article>`;
}
function filterParams(){
  const params={q:$('#search').value.trim(),split:$('#split-filter').value,trait:$('#trait-filter').value,trait_min:$('#trait-min').value,trait_max:$('#trait-max').value,sort:$('#sort').value,limit:PER_PAGE,offset:state.page*PER_PAGE};
  if(state.view!=='authors'){
    params.author=$('#author-filter').value.trim();
    const length=$('.chip.selected')?.dataset.length;
    if(length==='short')params.max_words=49;
    if(length==='medium'){params.min_words=50;params.max_words=249;}
    if(length==='long')params.min_words=250;
    if(state.customRange){params.min_words=state.customRange[0];params.max_words=state.customRange[1];}
  }
  if(state.view==='saved'){params.saved=1;params.ids=[...state.saved].join(',');}
  return params;
}
function hasFilters(){const p=filterParams();return Boolean(p.q||p.split||p.author||p.trait||p.min_words||p.max_words!==undefined);}
function filtersChanged(){clearTimeout(debounce);state.page=0;renderResults();}
function resetFilters(){
  state.customRange=null;
  $('#search').value='';$('#split-filter').value='';$('#author-filter').value='';$('#trait-filter').value='';$('#trait-min').value=0;$('#trait-max').value=100;$('#trait-range').hidden=true;
  $$('.chip').forEach(b=>b.classList.toggle('selected',b.dataset.length===''));
  $('#clear-search').hidden=true;filtersChanged();
}
function empty(title,message,action='reset'){return `<div class="empty-state">${icon('search')}<h2>${title}</h2><p>${message}</p><button class="button outline" data-empty-action="${action}">${action==='reset'?'Restablecer filtros':'Explorar posts'}</button></div>`;}
async function renderResults(){
  if(!state.stats||state.view==='overview')return;
  searchController?.abort();searchController=new AbortController();const req=++state.request;
  $('#results').classList.add('results-busy');$('#results').setAttribute('aria-busy','true');$('#pagination').hidden=true;
  $('#export-button').disabled=state.view==='authors';
  try{
    const data=await api(state.view==='authors'?'authors':'posts',filterParams(),searchController.signal);
    if(req!==state.request)return;
    state.total=data.total;
    if(state.page>0 && state.page*PER_PAGE>=data.total){state.page=Math.max(0,Math.ceil(data.total/PER_PAGE)-1);return renderResults();}
    $('#result-count').textContent=num(data.total);
    $('#result-type').textContent=state.view==='authors'?' autores':state.view==='saved'?' posts guardados':' posts';
    $('#active-filter-label').textContent=state.customRange?`· ${state.customRange[0]}–${state.customRange[1]===1000000?'∞':state.customRange[1]} palabras`:hasFilters()?'· con filtros':'';
    $('#results').className=state.view==='authors'?'author-grid':'post-grid';
    if(!data.items.length){
      $('#results').innerHTML=state.view==='saved'&&!state.saved.size?empty('Un lugar para volver a leer.','Guarda los posts que te interesen con el icono de marcador. Se conservarán en este navegador.','posts'):empty('No hay coincidencias.','Prueba con menos palabras o amplía los filtros de autor, longitud o rasgo.');
    } else {
      $('#results').innerHTML=data.items.map(state.view==='authors'?authorCard:postCard).join('');
    }
    const start=state.page*PER_PAGE+1,end=Math.min((state.page+1)*PER_PAGE,data.total);
    $('#page-info').textContent=data.total?`${num(start)}–${num(end)} de ${num(data.total)} · Página ${num(state.page+1)} de ${num(Math.ceil(data.total/PER_PAGE))}`:'';
    $('#prev-page').disabled=state.page===0;$('#next-page').disabled=end>=data.total;
    $('#pagination').hidden=!data.total;
    $('#export-button').disabled=state.view==='authors'||!data.total;
  }catch(e){if(e.name!=='AbortError'&&req===state.request){$('#results').innerHTML=`<div class="error-box">${esc(e.message)} <button class="text-button" data-retry>Reintentar</button></div>`;$('#result-count').textContent='—';}}
  finally{if(req===state.request){$('#results').classList.remove('results-busy');$('#results').setAttribute('aria-busy','false');}}
}
function metrics(){
  const s=state.stats,train=s.splits.find(x=>x.split==='train'),test=s.splits.find(x=>x.split==='test');
  $('#metrics').innerHTML=[['posts','Posts disponibles',num(s.posts),'Corpus completo, sin sumar las partes'],['authors','Voces en el corpus',num(s.authors),`<b>${num(train?.authors)} train</b> · ${num(test?.authors)} test`],['text','Palabras por post',decimal(s.words/s.posts),'Media de palabras separadas por espacios'],['chart','Rasgos de personalidad','5','Etiquetas de autor · escala de 0 a 100']].map(([i,l,v,n])=>`<div class="metric"><div class="metric-label">${icon(i)}${l}</div><div class="metric-value">${v}</div><div class="metric-note">${n}</div></div>`).join('');
  $('#nav-posts').textContent=compact(s.posts);$('#nav-authors').textContent=num(s.authors);$('#nav-saved').textContent=num(state.saved.size);
}
const titles={posts:['EL TEXTO, EN CONTEXTO','Un corpus, muchas voces.','Lee los posts. Conoce a sus autores. Encuentra conexiones.'],authors:['DETRÁS DE CADA TEXTO','Conoce a quienes escriben.','Explora sus textos y compara las cinco etiquetas de personalidad.'],overview:['EL MAPA DEL CORPUS','La perspectiva completa.','Volumen, distribución y etiquetas: entiende qué hay en estos archivos.'],saved:['TU LISTA DE LECTURA','Textos para volver.','Los posts que has guardado, reunidos en un solo lugar.']};
function go(view, resetSearch=true){
  if(!titles[view])view='posts';
  searchController?.abort();state.request++;clearTimeout(debounce);
  const previous=state.view;state.view=view;state.page=0;
  if(resetSearch&&((previous==='authors')!==(view==='authors')))$('#search').value='';
  history.replaceState(null,'',`#${view}`);
  $$('.nav-item').forEach(b=>{b.classList.toggle('active',b.dataset.view===view);if(b.dataset.view===view)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});
  const [eye,title,subtitle]=titles[view];$('#eyebrow').textContent=eye;$('#page-title').textContent=title;$('#page-subtitle').textContent=subtitle;
  document.title=`${view==='posts'?'Posts':view==='authors'?'Autores':view==='overview'?'Vista general':'Guardados'} · Entre líneas`;
  $('#explorer').hidden=view==='overview';$('#overview').hidden=view!=='overview';
  $('#export-button').hidden=view==='overview'||view==='authors';
  $('#author-field').hidden=view==='authors';$('#length-field').hidden=view==='authors';
  $('#search').placeholder=view==='authors'?'Busca un autor por su nombre…':'Busca una palabra, una idea…';
  $('#search').setAttribute('aria-label',view==='authors'?'Buscar autores por nombre':'Buscar en el texto de los posts');
  $('#search-hint').textContent=view==='authors'?'Busca cualquier parte del nombre de usuario.':'Búsqueda por palabras, sin distinguir mayúsculas ni acentos. Se buscan todos los términos.';
  $('#sort').innerHTML=view==='authors'?'<option value="posts">Más posts primero</option><option value="name">Nombre de usuario</option><option value="words">Más palabras primero</option>'+Object.entries(traitNames).map(([k,v])=>`<option value="${k}">Mayor ${v.toLowerCase()}</option>`).join(''):'<option value="original">Orden del archivo</option><option value="longest">Más largos primero</option><option value="shortest">Más breves primero</option>';
  $('#clear-search').hidden=!$('#search').value;
  if(view==='overview')renderOverview();else renderResults();
}

function renderOverview(){
  const s=state.stats,max=Math.max(...s.lengths),labels=['< 25','25–49','50–99','100–249','250–499','500+'];
  $('#overview').innerHTML=`<div class="overview-grid"><section class="panel"><div class="overview-heading"><div><h2>¿Cuánto dicen los posts?</h2><p>Distribución por número de palabras</p></div>${icon('text')}</div><div class="bar-chart">${s.lengths.map((n,i)=>`<button class="bar-item" data-bucket="${i}" aria-label="${labels[i]} palabras: ${num(n)} posts. Ver posts."><span class="bar-value">${compact(n)}</span><span class="bar" style="height:${Math.max(1,n/max*140)}px"></span></button>`).join('')}</div><div class="bar-labels">${labels.map(l=>`<span>${esc(l)}</span>`).join('')}</div><p class="chart-note">Pulsa una barra para explorar ese tramo de longitud.</p></section>
    <section class="panel"><div class="overview-heading"><div><h2>Dos conjuntos, una biblioteca.</h2><p>Autores, con y sin etiquetas de personalidad</p></div></div><div class="split-track">${s.splits.map(x=>`<span class="${x.split}" style="width:${x.authors/s.authors*100}%" title="${esc(x.split)}: ${num(x.authors)} autores"></span>`).join('')}</div><div class="split-legend">${s.splits.map(x=>`<div><span class="swatch ${x.split}"></span>${x.split==='unlisted'?'Sin conjunto':x.split==='train'?'Train':'Test'}<b>${num(x.authors)}</b><span class="muted">${num(x.posts)} posts</span></div>`).join('')}</div><p class="chart-note">Train contiene las etiquetas disponibles. En test, las celdas vacías se conservan como valores ausentes.</p><button class="text-button" data-go="authors">Explorar autores</button></section>
    <section class="panel overview-traits"><div class="overview-heading"><div><h2>El perfil medio de train.</h2><p>Media por autor, sin ponderar por cantidad de posts</p></div></div>${traitRows(Object.fromEntries(Object.keys(traitNames).map(t=>[t,s.traits[t].mean])))}<p class="chart-note">Escala original de 0 a 100. Calculada con los valores disponibles de cada rasgo; no incluye celdas vacías.</p></section>
    <section class="panel"><div class="overview-heading"><div><h2>Las voces más presentes.</h2><p>Autores con mayor número de posts</p></div></div>${s.top_authors.slice(0,7).map(a=>`<div class="top-author-row"><button class="author-link" data-author="${esc(a.username)}">${esc(a.username)}</button><div class="trait-track"><div class="trait-fill" style="width:${a.posts/s.top_authors[0].posts*100}%"></div></div><span class="count">${num(a.posts)}</span></div>`).join('')}</section>
    <section class="panel full"><div class="overview-heading"><div><h2>De dónde sale lo que ves.</h2><p>Archivos leídos directamente de la carpeta de datos</p></div></div><div class="source-list">${s.sources.map(f=>`<div>${esc(f.name)}<span>${decimal(f.bytes/1024/1024)} MiB</span></div>`).join('')}</div><p class="chart-note">${num(s.posts)} filas de posts y ${num(s.words)} palabras en total. Si existe posts_v2.csv, las dos partes se omiten para no sumar el mismo corpus otra vez. El orden de los posts es el del archivo; no hay fechas en estos datos.</p></section></div>`;
}

function openModal(context,html,wide=false){
  lastFocus=document.activeElement;state.modalRequest++;
  $('#modal-context').textContent=context;$('#modal-content').innerHTML=html;$('.modal').classList.toggle('wide',wide);$('#modal').hidden=false;document.body.style.overflow='hidden';$('.modal').scrollTop=0;$('#modal-close').focus();
  return state.modalRequest;
}
function closeModal(){state.modalRequest++;$('#modal').hidden=true;document.body.style.overflow='';if(lastFocus?.isConnected)lastFocus.focus();}
async function readPost(id){
  const request=openModal('LECTURA DEL POST','<h2 id="modal-title">Abriendo el texto…</h2>');
  try{
    const p=state.posts.get(id)||await api('post',{id});
    if(request!==state.modalRequest)return;
    state.posts.set(id,p);
    $('#modal-content').innerHTML=`<div class="card-top">${avatar(p.username,p.split)}<div class="card-top-text"><h2 id="modal-title">Un post de ${esc(p.username)}</h2></div></div><div class="detail-label">POST ${num(p.id)} · ${num(p.words)} palabras · ${num(p.chars)} caracteres &nbsp; ${badge(p.split)}</div><div class="detail-actions"><button class="button outline" data-author="${esc(p.username)}">Ver autor</button><button class="button outline" data-copy="${p.id}">Copiar texto</button><span>${saveButton(p.id)}</span></div><div class="post-text" lang="en">${highlight(p.body)}</div><div class="section-note">Texto original del CSV. El identificador corresponde a su posición en el archivo, no a una fecha de publicación.</div>`;
  }catch(e){if(request===state.modalRequest)$('#modal-content').innerHTML=`<h2 id="modal-title">No se pudo abrir el post</h2><p>${esc(e.message)}</p>`;}
}
async function showAuthor(username){
  const request=openModal('PERFIL DE AUTOR','<h2 id="modal-title">Abriendo el perfil…</h2>');
  try{
    const [a,posts]=await Promise.all([state.authors.get(username)||api('author',{username}),api('posts',{author:username,limit:5})]);
    if(request!==state.modalRequest)return;
    state.authors.set(username,a);posts.items.forEach(p=>state.posts.set(p.id,p));
    const selected=state.comparison.includes(username),hasTraits=Object.keys(traitNames).some(k=>a[k]!==null);
    $('#modal-content').innerHTML=`<div class="profile-name">${avatar(username,a.split)}<div><h2 id="modal-title">${esc(username)}</h2>${badge(a.split)}</div></div><div class="profile-stats"><div><strong>${num(a.posts)}</strong>Posts</div><div><strong>${num(a.words)}</strong>Palabras</div><div><strong>${a.posts?decimal(a.words/a.posts):'—'}</strong>Palabras por post</div></div><div class="detail-actions"><button class="button primary" data-filter-author="${esc(username)}">Explorar sus posts</button><button class="button outline ${selected?'selected':''}" data-compare="${esc(username)}" aria-pressed="${selected}">${selected?'Seleccionado para comparar':'Añadir a comparación'}</button></div><section class="panel"><h3>Cinco rasgos, en contexto.</h3>${hasTraits?traitRows(a):'<div class="no-traits">Este autor no tiene etiquetas de personalidad disponibles.</div>'}<p class="trait-description">Valores proporcionados por el dataset, en una escala de 0 a 100. Describen al autor, no a cada post; no son un diagnóstico ni una predicción del visor.</p></section><h3>Una primera lectura</h3><p class="detail-label">${posts.items.length} primeros posts de ${num(a.posts)}, en el orden original.</p>${posts.items.map(p=>`<article class="profile-post"><span class="tiny-meta">POST ${num(p.id)} · ${num(p.words)} palabras</span><div class="post-text post-preview" lang="en">${esc(p.body)}</div><button class="read-button" data-read="${p.id}">Leer completo</button></article>`).join('')||'<p class="muted">No hay posts para este autor.</p>'}`;
  }catch(e){if(request===state.modalRequest)$('#modal-content').innerHTML=`<h2 id="modal-title">No se pudo abrir el perfil</h2><p>${esc(e.message)}</p>`;}
}
function save(id){
  if(state.saved.has(id))state.saved.delete(id);else {if(state.saved.size>=500)return toast('Puedes guardar hasta 500 posts.');state.saved.add(id);}
  try{localStorage.setItem('entre-lineas-saved',JSON.stringify([...state.saved]));}catch{toast('El navegador no permite guardar la lista de forma permanente.');}
  $$(`[data-save="${id}"]`).forEach(b=>{const on=state.saved.has(id);b.classList.toggle('saved',on);b.setAttribute('aria-pressed',on);b.setAttribute('aria-label',on?'Quitar de guardados':'Guardar post');b.title=on?'Quitar de guardados':'Guardar post';});
  $('#nav-saved').textContent=num(state.saved.size);
  if(state.view==='saved')renderResults();
}
function toggleCompare(username){
  const i=state.comparison.indexOf(username);
  if(i>=0)state.comparison.splice(i,1);else {if(state.comparison.length===4)return toast('Compara hasta cuatro autores a la vez.');state.comparison.push(username);}
  updateComparison();
}
function updateComparison(){
  $('#compare-tray').hidden=!state.comparison.length;
  $('#compare-count').textContent=`${state.comparison.length} ${state.comparison.length===1?'autor seleccionado':'autores seleccionados'}`;
  $('#compare-names').textContent=state.comparison.join(' · ');$('#compare-open').disabled=state.comparison.length<2;
  $$('[data-compare]').forEach(b=>{const on=state.comparison.includes(b.dataset.compare);b.classList.toggle('selected',on);b.setAttribute('aria-pressed',on);b.textContent=on?'Seleccionado':'Comparar';});
}
async function compare(){
  const names=[...state.comparison];if(names.length<2)return;
  const request=openModal('COMPARACIÓN DE AUTORES','<h2 id="modal-title">Preparando los perfiles…</h2>',true);
  try{
    const authors=await Promise.all(names.map(username=>state.authors.get(username)||api('author',{username})));
    if(request!==state.modalRequest)return;
    const colors=['#658052','#b4744e','#5d8895','#98789f'];
    $('#modal-content').innerHTML=`<h2 id="modal-title">Diferentes formas de ser.</h2><p class="modal-subtitle">Etiquetas originales de cada autor, puestas una al lado de la otra.</p><div class="comparison-scroll"><table class="compare-table"><thead><tr><th>Autor</th>${authors.map((a,i)=>`<th><span class="compare-dot" style="--compare-color:${colors[i]}"></span>${esc(a.username)}<br>${badge(a.split)}</th>`).join('')}</tr></thead><tbody><tr><th>Posts</th>${authors.map(a=>`<td><strong>${num(a.posts)}</strong></td>`).join('')}</tr><tr><th>Palabras por post</th>${authors.map(a=>`<td>${a.posts?decimal(a.words/a.posts):'—'}</td>`).join('')}</tr>${Object.entries(traitNames).map(([t,label])=>`<tr><th>${label}<span class="baseline">Media train: ${decimal(state.stats.traits[t].mean)}</span></th>${authors.map((a,i)=>`<td><strong>${a[t]===null?'—':decimal(a[t])}</strong>${a[t]===null?'<span class="baseline">Sin etiqueta</span>':`<div class="trait-track"><div class="trait-fill" style="width:${a[t]}%;background:${colors[i]}"></div></div>`}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p class="trait-description">Escala de 0 a 100. «—» indica un dato ausente, no un cero. La media de referencia se calcula por autor con los valores disponibles.</p>`;
  }catch(e){if(request===state.modalRequest)$('#modal-content').innerHTML=`<h2 id="modal-title">No se pudo preparar la comparación</h2><p>${esc(e.message)}</p>`;}
}
function guide(){openModal('GUÍA DE LECTURA',`<div class="guide-content"><h2 id="modal-title">Antes de sacar conclusiones.</h2><p>Este visor permite leer el corpus tal como viene en los CSV y relacionar sus posts con las etiquetas de sus autores.</p><h3>Qué contiene cada archivo</h3><dl><dt>posts_v2.csv</dt><dd>Dos columnas: username y body. El texto se muestra completo y se conserva su orden. No hay fechas, votos, temas ni etiquetas por post.</dd><dt>authors_train.csv</dt><dd>Autores con etiquetas de personalidad. También hay algunas celdas vacías: cada rasgo se trata de forma independiente.</dd><dt>authors_test.csv</dt><dd>Autores con las celdas de personalidad vacías. Se muestran como datos ausentes y se excluyen de las medias.</dd><dt>posts_v2_parte_1.csv y parte_2.csv</dt><dd>Alternativa al archivo completo. Si existe el CSV completo, el visor no importa las partes para evitar sumar dos veces el corpus.</dd></dl><h3>Qué significan los cinco rasgos</h3><dl>${Object.entries(traitNames).map(([k,v])=>`<dt>${v} <span class="muted">· ${k}</span></dt><dd>${traitDescriptions[k]}</dd>`).join('')}</dl><p>Las etiquetas tienen valores de 0 a 100. No son porcentajes de probabilidad. Son datos del corpus: el visor no calcula personalidad a partir de lo que alguien escribe ni ofrece diagnósticos.</p><h3>Cómo explorar</h3><p>La búsqueda encuentra todas las palabras introducidas, sin distinguir mayúsculas ni acentos. No busca fragmentos dentro de palabras ni interpreta operadores. En Autores, busca fragmentos del nombre de usuario.</p><p>Combina conjunto, autor, longitud y rasgo para acotar la lectura. El filtro de rasgo siempre usa la etiqueta del autor. Puedes comparar hasta cuatro perfiles y guardar hasta 500 posts en este navegador.</p><p>«Exportar selección» descarga todos los posts que cumplen los filtros, con texto y etiquetas; no solo la página visible. Las palabras se cuentan separando el texto por espacios y saltos de línea.</p><h3>Tu carpeta, tu corpus</h3><p>Todo funciona en este ordenador, sin servicios externos ni tipografías descargadas. El índice se reutiliza al abrir la herramienta y se reconstruye si cambian los archivos. Los guardados pertenecen al navegador y al puerto utilizados; si sustituyes el corpus, conviene vaciar la lista.</p></div>`);}

$$('.nav-item').forEach(b=>b.addEventListener('click',()=>go(b.dataset.view)));
$('.brand').addEventListener('click',e=>{e.preventDefault();go('posts');});
$('#search').addEventListener('input',()=>{clearTimeout(debounce);$('#clear-search').hidden=!$('#search').value;debounce=setTimeout(filtersChanged,300);});
$('#clear-search').addEventListener('click',()=>{$('#search').value='';$('#clear-search').hidden=true;filtersChanged();$('#search').focus();});
['split-filter','author-filter','trait-min','trait-max','sort'].forEach(id=>$('#'+id).addEventListener('change',()=>{
  if(id==='trait-min'||id==='trait-max'){
    const min=Math.max(0,Math.min(100,Number($('#trait-min').value)||0)),max=Math.max(0,Math.min(100,Number($('#trait-max').value)||0));
    $('#trait-min').value=Math.min(min,max);$('#trait-max').value=Math.max(min,max);
  }
  filtersChanged();
}));
$('#trait-filter').addEventListener('change',()=>{$('#trait-range').hidden=!$('#trait-filter').value;filtersChanged();});
$$('.chip').forEach(b=>b.addEventListener('click',()=>{$$('.chip').forEach(c=>c.classList.toggle('selected',c===b));state.customRange=null;filtersChanged();}));
$('#reset-filters').addEventListener('click',resetFilters);
$('#prev-page').addEventListener('click',()=>{state.page--;renderResults();$('.results-area').scrollIntoView({block:'start',behavior:'instant'});});
$('#next-page').addEventListener('click',()=>{state.page++;renderResults();$('.results-area').scrollIntoView({block:'start',behavior:'instant'});});
$('#export-button').addEventListener('click',()=>{const params=filterParams();delete params.limit;delete params.offset;const a=document.createElement('a');a.href='/api/export?'+new URLSearchParams(params);a.download='posts_filtrados.csv';a.click();toast('Preparando la descarga de todos los resultados filtrados.');});
$('#guide-open').addEventListener('click',guide);
$('#guide-footer').addEventListener('click',guide);
$('#modal-close').addEventListener('click',closeModal);
$('#modal').addEventListener('click',e=>{if(e.target===$('#modal'))closeModal();});
$('#compare-clear').addEventListener('click',()=>{state.comparison=[];updateComparison();});
$('#compare-open').addEventListener('click',compare);
document.addEventListener('click',async e=>{
  const b=e.target.closest('button');if(!b)return;
  if(b.dataset.read)readPost(Number(b.dataset.read));
  if(b.dataset.author)showAuthor(b.dataset.author);
  if(b.dataset.save)save(Number(b.dataset.save));
  if(b.dataset.compare)toggleCompare(b.dataset.compare);
  if(b.dataset.go)go(b.dataset.go);
  if(b.hasAttribute('data-retry'))renderResults();
  if(b.dataset.emptyAction){if(b.dataset.emptyAction==='reset')resetFilters();else go('posts');}
  if(b.dataset.filterAuthor){const username=b.dataset.filterAuthor;closeModal();resetFilters();$('#author-filter').value=username;go('posts');}
  if(b.dataset.copy){try{const p=state.posts.get(Number(b.dataset.copy));await navigator.clipboard.writeText(p.body);toast('Texto copiado.');}catch{toast('No se pudo copiar. Puedes seleccionar el texto del post.');}}
  if(b.dataset.bucket!==undefined){
    const i=Number(b.dataset.bucket),ranges=[[0,24],[25,49],[50,99],[100,249],[250,499],[500,1000000]];
    resetFilters();go('posts');state.customRange=ranges[i];renderResults();
  }
});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&!$('#modal').hidden){closeModal();return;}
  if(e.key==='/'&&$('#modal').hidden&&state.view!=='overview'&&!['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)){e.preventDefault();$('#search').focus();}
  if(e.key==='Tab'&&!$('#modal').hidden){const focusables=$$('.modal button,.modal a,.modal input,.modal select').filter(x=>!x.disabled&&!x.hidden),first=focusables[0],last=focusables[focusables.length-1];if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}}
});
window.addEventListener('hashchange',()=>go(location.hash.slice(1)));

async function init(){
  try{
    const status=await api('status');
    if(status.error){$('#loading-phase').textContent=status.error;$('.loading-ring').hidden=true;return;}
    if(!status.ready){$('#loading-phase').textContent=status.phase;setTimeout(init,1500);return;}
    const [stats,authors]=await Promise.all([api('stats'),api('authors',{limit:2000,sort:'name'})]);
    state.stats=stats;
    authors.items.forEach(a=>state.authors.set(a.username,a));
    $('#author-options').innerHTML=authors.items.map(a=>`<option value="${esc(a.username)}"></option>`).join('');
    metrics();$('#loading').hidden=true;$('#app').hidden=false;
    go(location.hash.slice(1)||'posts',false);
  }catch(e){$('#loading-phase').textContent=e.message;setTimeout(init,4000);}
}
init();
