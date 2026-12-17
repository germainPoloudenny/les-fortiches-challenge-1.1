'use strict'

async function verifyStructure(data,hkl){
 const bytes=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(hkl))
 const hash=Array.from(new Uint8Array(bytes),b=>b.toString(16).padStart(2,'0')).join('')
 if(hash!==data.sha256['input.hkl'])throw Error('No precomputed solution for this HKL.')
 const labels=new Map()
 const atoms=data.atoms.map((atom,i)=>{
  if(labels.has(atom.label)||!/^([CO])\d+$/.test(atom.label))throw Error('Invalid atom label.')
  labels.set(atom.label,i)
  if([atom.xyz,atom.solution].some(p=>p.length!==3||!p.every(Number.isFinite)))throw Error('Invalid coordinates.')
  const delta=atom.solution.map((x,j)=>x-atom.xyz[j])
  return {...atom,delta,distance:Math.hypot(...delta)}
 })
 const rms=Math.sqrt(atoms.reduce((s,a)=>s+a.distance**2,0)/atoms.length)
 const max=Math.max(...atoms.map(a=>a.distance))
 const fit=data.alignment
 if(atoms.length!==13||fit.element_matches!==atoms.length*4||
    !(Math.abs(rms-fit.rmsd_A)<1e-9&&Math.abs(max-fit.max_error_A)<1e-9))
  throw Error('Inconsistent structure comparison.')
 const bonds=data.bonds.map(pair=>pair.map(label=>{
  if(!labels.has(label))throw Error('Unknown bond endpoint.')
  return labels.get(label)
 }))
 return {atoms,bonds,rms,max,group:data.group,matches:fit.element_matches}
}

function createStructureViewer($){
 const cv=$('overlay'),body=$('atomRows'),button=$('structure')
 let model,axes,request=0,selected=0,tilt=.6,yaw=0,drag=null,targets=[]
 const fmt=x=>x.toFixed(3)
 function select(i){
  selected=i
  for(const row of body.rows)row.setAttribute('aria-selected',String(row.sectionRowIndex===i))
  const atom=model.atoms[i]
  $('atomDistance').textContent=atom.label+' · '+fmt(atom.distance)+' Å'
  draw()
 }
 function populate(){
  axes=molecularAxes(model.atoms)
  $('matches').textContent=model.matches/4+' / '+model.atoms.length
  $('elements').textContent=model.matches+' / '+model.atoms.length*4
  $('rmsd').textContent=fmt(model.rms)+' Å'
  $('maxError').textContent=fmt(model.max)+' Å'
  $('solutionGroup').textContent=model.group
  model.atoms.forEach((atom,i)=>{
   const row=body.insertRow()
   row.tabIndex=0
   for(const v of [atom.label,...atom.delta.map(fmt),fmt(atom.distance)])row.insertCell().textContent=v
   row.onclick=()=>select(i)
   row.onkeydown=e=>{
    if(['Enter',' '].includes(e.key)){e.preventDefault();select(i)}
   }
  })
  select(0)
 }
 function clearModel(){
  model=null;drag=null;targets=[]
  body.replaceChildren()
  $('overlayWorkspace').hidden=true
 }
 function display(verified,title){
  clearModel()
  model=verified
  $('validationType').textContent=title
  $('overlayWorkspace').hidden=false
  $('models').value='both'
  yaw=0;tilt=.6
  populate()
 }
 function files(items){
  const select=$('solveFiles')
  select.replaceChildren()
  for(const name of Object.keys(items))select.append(new Option(name,name))
  select.disabled=$('saveFile').disabled=!Object.keys(items).length
  $('saveFile').onclick=()=>download(select.value,items[select.value])
  $('showLog').disabled=!('input.log' in items)
  $('logText').textContent=items['input.log']||''
  $('showLog').onclick=()=>$('solverLog').showModal()
 }
 async function bind(hkl,kind,token){
  const version=++request
  const solve=$('solve'),status=$('solveStatus')
  clearModel()
  files({})
  solve.disabled=true
  solve.onclick=null
  status.textContent='Checking for SHELXT…'
  button.disabled=kind==='demo'
  button.title=button.disabled?'Requires an experimental HKL.':''
  if(button.disabled)return
  const info=post('solver').catch(e=>({error:e.message}))
  try{
   const response=await fetch('structure.json')
   if(!response.ok)throw Error('Structure data unavailable.')
   const verified=await verifyStructure(await response.json(),hkl)
   if(request!==version)return
   display(verified,'Precomputed validation')
  }catch(e){
   if(request!==version)return
   button.title=e.message
  }
  const config=await info
  if(request!==version)return
  if(config.error){status.textContent=config.error;return}
  const inputs={'input.ins':config.instructions,'input.hkl':hkl}
  files(inputs)
  if(!config.available){
   status.textContent='SHELXT not found. Add shelxt to PATH and restart the app, or download both inputs.'
   return
  }
  status.textContent='Local SHELXT · all reflections · first solution'
  solve.disabled=false
  solve.onclick=async()=>{
   solve.disabled=true
   clearModel()
   files(inputs)
   status.textContent='Running SHELXT locally…'
   try{
    const reply=await post('solve',kind==='reference'?'reference':token)
    if(request!==version)return
    files(reply.files)
    if(!reply.model){
     const reasons={no_solution:'No solution found',other_group:'Different space group',other_elements:'Unexpected elements',site_count_or_occupancy:'Unexpected atom count or occupancy',geometry:'RMSD exceeds 0.2 Å',labels:'Element mismatch'}
     status.textContent=(reply.error||reasons[reply.status]||'Validation failed')+'. See comparison.json.'
     return
    }
    const verified=await verifyStructure(reply.model,hkl)
    if(request!==version)return
    display(verified,'Local SHELXT validation')
    status.textContent='Local run complete · input_a.res vs ACSALA33'
   }catch(e){
    if(request===version)status.textContent='Local run failed. '+e.message
   }finally{
    if(request===version)solve.disabled=false
   }
  }
 }
 function draw(){
  if(!model||$('structureView').hidden)return
  const w=cv.clientWidth,h=cv.clientHeight
  if(!w||!h)return
  const g=cv.getContext('2d'),dpr=window.devicePixelRatio||1
  cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr)
  g.setTransform(dpr,0,0,dpr,0,0)
  const {m,e1,f2,f3}=axes
  const scale=Math.min(w,h)/10
  function project(p){
   const dot=v=>p.reduce((s,x,i)=>s+(x-m[i])*v[i],0)
   const x=dot(e1),y=dot(f2),z=dot(f3)
   const u=x*Math.cos(yaw)+z*Math.sin(yaw),v=z*Math.cos(yaw)-x*Math.sin(yaw)
   return [w/2+scale*u,h/2-scale*(y*Math.cos(tilt)+v*Math.sin(tilt)),v*Math.cos(tilt)-y*Math.sin(tilt)]
  }
  const radius=Math.max(4,scale*.113)
  const layers=['xyz','solution'].filter(k=>$('models').value==='both'||$('models').value===k)
  targets=[]
  for(const key of layers){
   const ref=key==='xyz',color=ref?'#FF8A3D':'#39A7FF'
   const points=model.atoms.map(a=>project(a[key]))
   g.strokeStyle=color;g.lineWidth=2;g.globalAlpha=.72
   g.setLineDash(ref?[5,4]:[])
   for(const [a,b] of model.bonds){
    g.beginPath();g.moveTo(...points[a].slice(0,2));g.lineTo(...points[b].slice(0,2));g.stroke()
   }
   g.setLineDash([]);g.globalAlpha=1
   points.forEach(([x,y,z],i)=>targets.push({x,y,z,i,color,ref}))
  }
  for(const {x,y,i,color,ref} of targets.sort((a,b)=>a.z-b.z)){
   g.beginPath();g.arc(x,y,radius*(ref?1.32:1),0,2*Math.PI)
   g.strokeStyle=color;g.fillStyle=color;g.lineWidth=2
   if(ref)g.stroke()
   else g.fill()
   if(i===selected){
    g.beginPath();g.arc(x,y,radius*1.9,0,2*Math.PI)
    g.strokeStyle='#FFD447';g.stroke()
   }
  }
  g.font='bold 14px system-ui';g.textAlign='center'
  for(const {x,y,i,ref} of targets){
   if((ref&&layers.length>1)||(!$('atomNames').checked&&i!==selected))continue
   const label=model.atoms[i].label
   g.strokeStyle='#070A12';g.lineWidth=4;g.strokeText(label,x,y-radius-7)
   g.fillStyle=i===selected?'#FFD447':'#F2F5FA';g.fillText(label,x,y-radius-7)
  }
 }
 cv.onpointerdown=e=>{
  cv.setPointerCapture(e.pointerId)
  drag={x:e.clientX,y:e.clientY,yaw,tilt}
 }
 cv.onpointermove=e=>{
  if(!drag)return
  yaw=drag.yaw+(e.clientX-drag.x)*.012
  tilt=drag.tilt+(e.clientY-drag.y)*.012
  draw()
 }
 cv.onpointerup=e=>{
  if(!drag)return
  const click=Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5
  drag=null
  if(!click)return
  const dist=p=>Math.hypot(p.x-e.offsetX,p.y-e.offsetY)
  const hit=targets.filter(p=>dist(p)<18).sort((a,b)=>dist(a)-dist(b))[0]
  if(hit){
   select(hit.i)
   const box=body.closest('.scroll')
   box.scrollTop=body.rows[hit.i].offsetTop-body.rows[0].offsetTop-box.clientHeight/2
  }
 }
 cv.onlostpointercapture=()=>{drag=null}
 cv.onkeydown=e=>{
  const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,1],ArrowUp:[0,-1]}[e.key]
  if(!delta)return
  e.preventDefault();yaw+=delta[0]*.1;tilt+=delta[1]*.1;draw()
 }
 $('resetPose').onclick=()=>{yaw=0;tilt=.6;draw()}
 $('models').onchange=$('atomNames').onchange=draw
 new ResizeObserver(draw).observe(cv)
 return {bind,draw}
}
