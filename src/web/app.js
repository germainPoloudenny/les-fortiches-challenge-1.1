'use strict'
const $=id=>document.getElementById(id)
const text=(id,value)=>{$(id).textContent=value}
const map=$('map'), ctx=map.getContext('2d')
let reference, result, list=[], frame, index=0, selected=-1, swapped=false
let pending=null, job=null, decoder=null, bitmap=null, mode='reference'
let zoom=1, dx=0, dy=0, drag=null
const integer=n=>n.toLocaleString('en-US')
// Detected maxima on the detector's cross (rows/columns 253–258) are readout artefacts, not Bragg reflections:
// they are not drawn (same ±2.5 px band as the team's detection checks).
const onCross=([x,y])=>Math.abs(x-255.5)<=2.5||Math.abs(y-255.5)<=2.5
function message(value){
 $('status').hidden=!value
 text('status',value)
}
function busy(value){
 for(const id of ['demo','open','ref','setup','gorun','godemo'])$(id).disabled=value
 $('run').disabled=value||!pending
 $('gorun').disabled=value||pickArch===null
 $('progress').hidden=!value
}
const views=['patterns','reciprocal','structure']
function view(active){
 for(const id of views){
  const button=$(id)
  $(button.getAttribute('aria-controls')).hidden=id!==active
  button.setAttribute('aria-pressed',String(id===active))
 }
 if(active==='reciprocal')renderPlanes(result.planes)
 if(active==='patterns')draw()
 if(active==='structure')structureViewer.draw()
}
for(const id of views)$(id).onclick=()=>view(id)
$('inspectChanges').onclick=()=>{
 $('filter').value='changed'
 view('patterns')
 filter()
 $('filter').focus()
}
const reasons={none:'No indexing solution',few:'Fewer than 12 indexed spots',refit:'Not retained after precession refit'}
function show(data,kind){
 if(!data.frames.length||!data.hkl.trim().endsWith('0.00    0.00'))throw Error('Incomplete reflection list.')
 result=data; mode=kind
 structureViewer.bind(data.hkl,kind,data.run)
 const rejected=$('rejected')
 rejected.replaceChildren()
 rejected.hidden=!data.planes
 for(const [key,indices] of Object.entries(data.planes?.rejections||{})){
  if(indices.length)rejected.append(new Option(reasons[key]+' ('+indices.length+')',key))
 }
 text('dataset',kind==='reference'?'Aspirin · Reference dataset (664 PED patterns)':kind==='demo'?'Simulated crystal · Synthetic dataset':'Aspirin · Local indexing run')
 text('desc',kind==='reference'?'Precomputed reflection maps · Load the PED archive to re-index locally.':kind==='demo'?'24 kinematically simulated patterns · Computed on this machine':'Indexed from your PED archive · Computed on this machine.')
 text('indexed',data.frames.filter(f=>f.swap!==undefined).length+' / '+data.frames.length)
 text('total',integer(data.hkl.trim().split('\n').length-1))
 $('export').disabled=false
 $('rawLabel').hidden=!decoder
 $('reciprocal').disabled=!data.planes
 $('reciprocal').title=data.planes?'':'Requires experimental cone data'
 $('filter').querySelector('[value=changed]').hidden=!data.planes?.changed.length
 $('sections').replaceChildren()
 $('hklPick').replaceChildren()
 view('patterns')
 $('filter').value='yes'
 filter()
}
function filter(){
 const key=$('filter').value
 const indices=key==='changed'?result.planes.changed:result.planes?.rejections[key]
 list=indices?indices.map(i=>result.frames[i]):result.frames.filter(f=>key==='all'||(key==='yes')===(f.swap!==undefined))
 text('n',list.length)
 $('num').max=list.length
 $('num').disabled=!list.length
 navigate(0)
}
function navigate(i){
 index=Math.max(0,Math.min(list.length-1,Math.trunc(i)||0))
 frame=list[index]
 $('num').value=frame?index+1:''
 $('prev').disabled=index<=0
 $('next').disabled=index>=list.length-1
 bitmap=null;selected=-1
 text('id',frame?frame.file:'No matching patterns')
 const nCross=frame?frame.points.filter(onCross).length:0
 text('count',frame?frame.points.length-nCross:'—')
 text('cross',frame?nCross:'—')
 text('pairs',frame?.pairs??'—')
 text('xy',frame?.center?frame.center.map(v=>v.toFixed(2)).join(', '):'—')
 text('match',frame?.labels.length??0)
 $('a').disabled=$('b').disabled=frame?.swap===undefined
 zoom=1;dx=0;dy=0
 choose(!!frame?.swap)
 if(frame&&decoder)decoder.postMessage({frame:frame.file})
}
function indices(tuple){
 const [,,h,k,l]=tuple
 return swapped?[l,-k,h]:[h,k,l]
}
function select(i){
 selected=i
 const rows=$('rows').children
 for(let j=0;j<rows.length;j++)rows[j].setAttribute('aria-selected',String(j===i))
 if(i>=0){
 const box=rows[i].parentNode.closest('.scroll')
 box.scrollTop=rows[i].offsetTop-rows[0].offsetTop-box.clientHeight/2
 }
 draw()
}
function choose(b){
 swapped=b
 document.body.classList.toggle('swap',b)
 for(const id of ['a','b'])$(id).setAttribute('aria-pressed',String(!$(id).disabled&&(id==='b')===b))
 const reason=frame?.swap===undefined&&Object.keys(reasons).find(key=>result.planes?.rejections[key].includes(result.frames.indexOf(frame)))
 text('choice',frame?.swap===undefined?(reasons[reason]||'Pattern not indexed · no axis assignment available.'):
 'Pipeline assignment: '+(frame.swap?'B (l −k h)':'A (h k l)')+' · RMS positional residual '+frame.rms[+b].toFixed(3)+' px'+(b!==frame.swap?' · alternative shown for comparison':''))
 $('rows').replaceChildren()
 for(const [i,t] of (frame?.labels||[]).entries()){
 const tr=document.createElement('tr')
 tr.tabIndex=0
 tr.onclick=()=>select(i)
 tr.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();select(i)}}
 for(const v of [...indices(t),t[0].toFixed(1),t[1].toFixed(1)]){
 const td=tr.insertCell();td.textContent=v
 }
 $('rows').append(tr)
 }
 select(selected)
}
function transform(){
 const width=map.clientWidth,height=map.clientHeight,scale=Math.min(width,height)/540*zoom
 return {width,height,scale,x:width/2+dx-256*scale,y:height/2+dy-256*scale}
}
function draw(){
 const {width,height,scale,x,y}=transform()
 if(!width||!height)return
 const dpr=window.devicePixelRatio||1
 map.width=Math.round(width*dpr);map.height=Math.round(height*dpr)
 ctx.setTransform(dpr,0,0,dpr,0,0)
 const pixels=bitmap&&$('raw').checked
 text('viewtype',!frame?'':pixels?'Detector intensity · log scale':'Reflection map · 512 × 512 px')
 if(!frame)return
 if(pixels)ctx.drawImage(bitmap,x,y,512*scale,512*scale)
 else {
 ctx.fillStyle='#070A12';ctx.fillRect(x,y,512*scale,512*scale)
 ctx.strokeStyle='#161E2B'
 for(let i=0;i<=512;i+=64){
 ctx.beginPath();ctx.moveTo(x+i*scale,y);ctx.lineTo(x+i*scale,y+512*scale)
 ctx.moveTo(x,y+i*scale);ctx.lineTo(x+512*scale,y+i*scale);ctx.stroke()
 }
 }
 const pt=([a,b])=>[x+(a+.5)*scale,y+(b+.5)*scale]
 const circle=(a,b,r,color,fill=false)=>{
 ctx.beginPath();ctx.arc(a,b,r,0,2*Math.PI)
 ctx.strokeStyle=ctx.fillStyle=color
 if(fill)ctx.fill();else ctx.stroke()
 }
 if($('spots').checked)for(const p of frame.points){
 if(onCross(p))continue
 const [a,b]=pt(p)
 circle(a,b,Math.max(2.4,1.7*scale),'#39A7FF',!pixels)
 }
 for(const [i,t] of frame.labels.entries()){
 const [a,b]=pt(t)
 if($('pred').checked){ctx.lineWidth=1.6;circle(a,b,Math.max(5,3.8*scale),swapped?'#39A7FF':'#FF8A3D');ctx.lineWidth=1}
 if(i===selected){ctx.lineWidth=2;circle(a,b,Math.max(9,6*scale),'#FFD447');ctx.lineWidth=1}
 if($('labels').checked||i===selected){
 ctx.font='600 13px Inter,"Segoe UI",sans-serif';ctx.fillStyle='#F2F5FA';ctx.strokeStyle='#070A12';ctx.lineWidth=3
 const label=indices(t).join(' ')
 ctx.strokeText(label,a+8,b-6);ctx.fillText(label,a+8,b-6);ctx.lineWidth=1
 }
 }
 if($('center').checked&&frame.center){
 const [a,b]=pt(frame.center)
 ctx.strokeStyle='#FFD447';ctx.lineWidth=2;ctx.beginPath()
 ctx.moveTo(a-11,b);ctx.lineTo(a+11,b);ctx.moveTo(a,b-11);ctx.lineTo(a,b+11);ctx.stroke()
 }
}
function magnify(factor,x=map.clientWidth/2,y=map.clientHeight/2){
 const value=Math.min(12,Math.max(1,zoom*factor))
 dx=(dx+map.clientWidth/2-x)*value/zoom+x-map.clientWidth/2
 dy=(dy+map.clientHeight/2-y)*value/zoom+y-map.clientHeight/2
 zoom=value
 if(zoom===1)dx=dy=0
 draw()
}
map.onwheel=e=>{e.preventDefault();magnify(e.deltaY<0?1.25:.8,e.offsetX,e.offsetY)}
map.onpointerdown=e=>{map.setPointerCapture(e.pointerId);drag=[e.offsetX,e.offsetY,dx,dy]}
map.onpointermove=e=>{if(drag&&zoom>1){dx=drag[2]+e.offsetX-drag[0];dy=drag[3]+e.offsetY-drag[1];draw()}}
map.onpointercancel=()=>{drag=null}
map.onpointerup=e=>{
 if(!frame||!drag)return
 const distance=Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1]);drag=null
 if(distance>5)return
 const {x,y,scale}=transform()
 let best=-1,limit=Math.max(12,5*scale)
 frame.labels.forEach(([a,b],i)=>{
 const d=Math.hypot(e.offsetX-x-(a+.5)*scale,e.offsetY-y-(b+.5)*scale)
 if(d<limit){best=i;limit=d}
 })
 select(best)
}
function onPixels(data){
 if(data.frame!==frame?.file)return
 const img=new ImageData(512,512),chars=atob(data.pixels)
 // same colour ramp as the video: navy → deep blue → blue → cyan → white
 const stops=[[0,[7,10,18]],[.3,[25,44,80]],[.5,[69,149,237]],[.7,[188,237,255]],[.9,[255,255,255]],[1,[255,255,255]]]
 const lut=new Uint8Array(768)
 for(let v=0;v<256;v++){
 const t=v/255;let j=0;while(j<stops.length-2&&t>stops[j+1][0])j++
 const [t0,c0]=stops[j],[t1,c1]=stops[j+1],f=Math.min(1,Math.max(0,(t-t0)/(t1-t0)))
 for(let c=0;c<3;c++)lut[3*v+c]=Math.round(c0[c]+(c1[c]-c0[c])*f)
 }
 for(let i=0;i<chars.length;i++){
 const v=chars.charCodeAt(i)
 img.data[4*i]=lut[3*v];img.data[4*i+1]=lut[3*v+1];img.data[4*i+2]=lut[3*v+2];img.data[4*i+3]=255
 }
 bitmap=document.createElement('canvas');bitmap.width=bitmap.height=512
 bitmap.getContext('2d').putImageData(img,0,0);draw()
}
function stop(reason){
 job?.terminate();job=null
 busy(false);message(reason)
}
// ---------- data & CIF setup
const CELL=[11.429,6.597,11.395,90,95.75,90]   // cell used by the indexing pipeline
let found={archives:[],cifs:[]},pickArch=null,molAtoms=null
new ResizeObserver(()=>{if(molAtoms)drawMol(molAtoms)}).observe($('mol'))
async function post(path,body){
 const r=await fetch(path,{method:'POST',headers:{'X-Local-App':'1'},body})
 if(!r.ok)throw Error(await r.text())
 return r.json()
}
const mb=n=>(n/2**20).toFixed(n>2**30?0:1)+' MB'
function radio(name,item,label,detail,warn){
 const l=document.createElement('label');l.className='item'+(warn?' warn':'')
 const i=document.createElement('input');i.type='radio';i.name=name;i.value=item.id
 const b=document.createElement('b');b.textContent=label
 const s=document.createElement('span');s.textContent=detail
 l.append(i,b,s);return [l,i]
}
let scanVersion=0, cifVersion=0
async function scan(){
 const version=++scanVersion
 pickArch=null
 $('gorun').disabled=true
 $('archlist').replaceChildren()
 $('ciflist').replaceChildren()
 text('setupmsg','Searching this computer…')
 try{
  const response=await post('scan')
  if(version!==scanVersion)return
  found=response
 }catch(e){if(version!==scanVersion)return;text('setupmsg','Search failed · '+e.message);return}
 const al=$('archlist'),cl=$('ciflist');al.replaceChildren();cl.replaceChildren()
 for(const a of found.archives){
  const [l,i]=radio('arch',a,a.name,a.folder+' · '+mb(a.size)+' · '+a.tiffs+' TIFF'+(a.cif_inside?' · contains a CIF':'')+(a.ok?'':' · expected 664'),!a.ok)
  i.disabled=!a.ok
  i.onchange=()=>{pickArch=a.id;$('gorun').disabled=false}
  if(a.ok&&pickArch===null){i.checked=true;pickArch=a.id}
  al.append(l)
 }
 if(!found.archives.length)al.textContent='No ZIP with TIFF patterns found. Use Browse, or put the organizers’ archive in Downloads.'
 for(const c of found.cifs){
  const [l,i]=radio('cif',c,c.name,c.folder+' · '+mb(c.size))
  i.onclick=()=>loadCif(()=>post('cif-local',String(c.id)))
  cl.append(l)
 }
 if(!found.cifs.length)cl.textContent='No CIF file found. Use Browse.'
 $('gorun').disabled=pickArch===null
 text('setupmsg',found.archives.length+' archive(s) and '+found.cifs.length+' CIF file(s) found.')
}
async function loadCif(get){
 const version=++cifVersion
 molAtoms=null
 $('cifdata').hidden=true
 $('cifempty').hidden=false
 try{
  const c=await get()
  if(version!==cifVersion)return
  showCif(c)
  text('setupmsg','Reference structure loaded: '+(c.name||c.block)+'.');message('Reference structure loaded: '+(c.name||c.block)+'.')
 }catch(e){if(version!==cifVersion)return;text('setupmsg','Cannot read this CIF · '+e.message);message('Cannot read this CIF · '+e.message)}
}
function showCif(c){
 $('cifempty').hidden=true;$('cifdata').hidden=false
 text('cifname',(c.name||'')+(c.block?' · data_'+c.block:''))
 text('cifsg',c.spacegroup||'—')
 text('cifabc',c.cell.slice(0,3).map(v=>v.toFixed(3)).join(' · '))
 text('cifang',c.cell.slice(3).map(v=>v.toFixed(2)).join(' · '))
 text('cifn',c.atoms.length)
 const da=Math.max(...[0,1,2].map(i=>Math.abs(c.cell[i]-CELL[i])/CELL[i]*100)),db=Math.max(...[3,4,5].map(i=>Math.abs(c.cell[i]-CELL[i])))
 text('cifdelta','≤ '+da.toFixed(2)+' % · ≤ '+db.toFixed(2)+'°'+(da<1&&db<0.5?' ✓ consistent':' ✗ different cell'))
 $('cifdelta').className=da<1&&db<0.5?'ok':'bad'
 molAtoms=c.atoms;drawMol(c.atoms)
}
function molecularAxes(atoms){
 // project onto the two main axes of the atom cloud (mean plane of the molecule)
 const n=atoms.length,m=[0,1,2].map(k=>atoms.reduce((s,a)=>s+a.xyz[k],0)/n),X=atoms.map(a=>a.xyz.map((v,k)=>v-m[k]))
 const C=[0,1,2].map(i=>[0,1,2].map(j=>X.reduce((s,p)=>s+p[i]*p[j],0)))
 const axis=(v0,ex)=>{let v=v0;for(let it=0;it<60;it++){let u=[0,1,2].map(i=>C[i][0]*v[0]+C[i][1]*v[1]+C[i][2]*v[2]);if(ex){const d=u[0]*ex[0]+u[1]*ex[1]+u[2]*ex[2];u=u.map((x,k)=>x-d*ex[k])}const L=Math.hypot(...u)||1;v=u.map(x=>x/L)}return v}
 const e1=axis([1,.3,.2]),f2=axis([.2,1,.3],e1)
 const f3=[e1[1]*f2[2]-e1[2]*f2[1],e1[2]*f2[0]-e1[0]*f2[2],e1[0]*f2[1]-e1[1]*f2[0]]
 return {X,e1,f2,f3,m}
}
function drawMol(atoms){
 const cv=$('mol'),w=cv.clientWidth||300,h=200,dpr=window.devicePixelRatio||1
 cv.width=w*dpr;cv.height=h*dpr;const g=cv.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h)
 if(!atoms.length)return
 const {X,e1,f2,f3}=molecularAxes(atoms),n=atoms.length
 const t=0.6,e2=f2.map((v,k)=>Math.cos(t)*v+Math.sin(t)*f3[k])   // tilt 35° out of the mean plane: out-of-plane groups stay visible
 const P=X.map(p=>[p[0]*e1[0]+p[1]*e1[1]+p[2]*e1[2],p[0]*e2[0]+p[1]*e2[1]+p[2]*e2[2]])
 const span=Math.max(...P.map(p=>Math.abs(p[0])))*2+2,spanY=Math.max(...P.map(p=>Math.abs(p[1])))*2+2
 const k=Math.min(w/span,h/spanY),sx=p=>w/2+p[0]*k,sy=p=>h/2-p[1]*k
 g.strokeStyle='#C9D1DC';g.lineWidth=Math.max(2,k*.16);g.lineCap='round'
 for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){
  const d=Math.hypot(...[0,1,2].map(q=>X[i][q]-X[j][q]))
  if(d<1.75){g.beginPath();g.moveTo(sx(P[i]),sy(P[i]));g.lineTo(sx(P[j]),sy(P[j]));g.stroke()}
 }
 const col={C:'#C9D1DC',O:'#FF3B4E',N:'#39A7FF'}
 for(let i=0;i<n;i++){g.beginPath();g.arc(sx(P[i]),sy(P[i]),Math.max(4,k*(atoms[i].el==='C'?.32:.38)),0,2*Math.PI);g.fillStyle=col[atoms[i].el]||'#FFD447';g.fill();g.lineWidth=2;g.strokeStyle='#0C111C';g.stroke()}
}
function start(file,local=null){
 if(job)return
 busy(true)
 $('progress').removeAttribute('value')
 message('Starting local calculation. Keep this tab open.')
 try{
 const w=job=new Worker('worker.js')
 w.onerror=()=>stop('Could not start the calculation. Check the Python terminal and retry.')
 w.onmessage=({data})=>{
 if(data.pixels){onPixels(data);return}
 if(data.error){
 if(w===decoder)message(data.error)
 else stop('Indexing failed · '+data.error)
 return
 }
 if(data.result){
 decoder?.terminate();decoder=w; job=null
 show(data.result,file||local!==null?'local':'demo')
 busy(false);message('')
 return
 }
 if(data.total){
 $('progress').max=data.total
 $('progress').value=data.current
 }
 message(data.stage+(data.stage==='Indexing'?' · '+data.current+' / '+data.total:'')+' · Keep this tab open. The previous result remains visible.')
 }
 w.postMessage(local!==null?{local:String(local)}:{file})
 }catch(e){stop(e.message)}
}
$('setup').onclick=()=>{$('setupdlg').showModal();scan()}
$('rescan').onclick=scan
$('archbrowse').onclick=()=>{$('setupdlg').close();$('zip').click()}
$('cifbrowse').onclick=()=>$('cif').click()
$('cifbtn').onclick=()=>$('cif').click()
$('cif').onchange=()=>{const f=$('cif').files[0];if(f)loadCif(async()=>({...await post('cif',f),name:f.name}));$('cif').value=''}
$('gorun').onclick=()=>{if(pickArch===null)return;$('setupdlg').close();start(null,pickArch)}
$('godemo').onclick=()=>{$('setupdlg').close();start(null)}
$('goref').onclick=()=>{$('setupdlg').close();$('ref').click()}
$('open').onclick=()=>$('zip').click()
$('zip').onchange=()=>{
 pending=$('zip').files[0]||null
 $('run').disabled=!pending
 message(pending?'Selected '+pending.name+' · Run indexing to process 664 TIFF images locally. Allow several minutes.':'')
}
$('demo').onclick=()=>start(null)
$('run').onclick=()=>start(pending)
$('ref').onclick=()=>{decoder?.terminate();decoder=null;message('');show(reference,'reference')}
$('about').onclick=()=>$('help').showModal()
$('prev').onclick=()=>navigate(index-1)
$('next').onclick=()=>navigate(index+1)
$('num').onchange=()=>navigate(Number($('num').value)-1)
$('filter').onchange=filter
$('a').onclick=()=>choose(false)
$('b').onclick=()=>choose(true)
$('plus').onclick=()=>magnify(1.4)
$('minus').onclick=()=>magnify(1/1.4)
$('fit').onclick=()=>magnify(0)
function download(name,content){
 const link=document.createElement('a')
 link.href=URL.createObjectURL(new Blob([content],{type:'text/plain'}))
 link.download=name
 link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000)
}
$('export').onclick=()=>download(mode==='demo'?'simulation.hkl':'aspirin-'+mode+'.hkl',result.hkl)
for(const id of ['spots','center','pred','labels','raw'])$(id).onchange=draw
new ResizeObserver(draw).observe(map)
for(const el of document.querySelectorAll('button,select,input'))el.disabled=el.id!=='about'&&!el.closest('dialog')
const structureViewer=createStructureViewer($)
fetch('reference.json').then(r=>r.json()).then(data=>{
 reference=data
 for(const el of document.querySelectorAll('button,select,input'))el.disabled=false
 show(data,'reference');busy(false)
}).catch(e=>message('Cannot open reference data. Reload this page. '+e.message))
