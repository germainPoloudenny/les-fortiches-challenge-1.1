'use strict'

// Coordinates are Miller indices. An inversion mate shares the original measurement.
function renderPlanes(data){
 const pick=document.getElementById('hklPick')
 const highlight=document.getElementById('highlight')
 const changed=document.getElementById('inspectChanges')
 const container=document.getElementById('sections')
 changed.textContent='Inspect '+data.changed.length+' patterns changed by parity'
 changed.disabled=!data.changed.length
 const labels={geometry:'Geometry only',consensus:'Intensity consensus',final:'Intensity + parity'}
 const keys=new Map()
 const cards=Object.entries(labels).map(([name,label])=>{
  const rows=new Map()
  for(const [h,l,I,sigma,n] of data[name]){
   const key=h+','+l
   keys.set(key,[h,l])
   rows.set(key,{I,sigma,n,ratio:I/sigma})
  }
  const card=document.createElement('section')
  card.innerHTML='<h3></h3><canvas width="960" height="960"></canvas><p></p><output></output>'
  card.querySelector('h3').textContent=label
  const canvas=card.querySelector('canvas')
  canvas.setAttribute('aria-label',label+' · h0l map. Use the reflection selector to inspect values.')
  function median(parity){
   const values=data[name].filter(([h])=>Math.abs(h%2)===parity).map(([, ,I,s])=>I/s).sort((a,b)=>a-b)
   const m=values.length>>1
   return values.length?((values[m]+values[(values.length-1)>>1])/2).toFixed(2):'—'
  }
  card.querySelector('p').textContent='Median I/σ(I) · odd h '+median(1)+' · even h '+median(0)
  return {card,canvas,rows}
 })
 container.replaceChildren(...cards.map(c=>c.card))
 const coords=[...keys.values()].sort(([a,b],[c,d])=>a-c||b-d)
 const extent=Math.max(...coords.flat().map(Math.abs))
 const step=420/extent
 const previous=pick.value
 pick.replaceChildren(...coords.map(([h,l])=>new Option('('+h+' 0 '+l+')',h+','+l)))
 if(keys.has(previous))pick.value=previous
 function update(){
  for(const {card,canvas,rows} of cards){
   const g=canvas.getContext('2d')
   g.fillStyle='#070A12'
   g.fillRect(0,0,960,960)
   g.font='25px monospace'
   g.textAlign='center'
   g.textBaseline='middle'
   for(let j=-extent;j<=extent;j++){
    if(highlight.checked&&j%2){
     g.fillStyle='rgba(255,138,61,.15)'
     g.fillRect(480+(j-.5)*step,42,step,876)
    }
    if(j%4===0){
     g.fillStyle='#C9D1DC'
     g.fillText(j,480+j*step,940)
     g.fillText(j,23,480-j*step)
    }
   }
   g.fillText('h',930,940)
   g.fillText('l',23,30)
   g.fillStyle='#53637b'
   g.fillRect(42,479,876,2)
   g.fillRect(479,42,2,876)
   for(const [key,r] of rows){
    const [h,l]=keys.get(key)
    const t=Math.min(1,Math.max(0,r.ratio/8))
    for(const sign of [-1,1]){
     g.beginPath()
     g.arc(480+sign*h*step,480-sign*l*step,step*.32,0,2*Math.PI)
     g.fillStyle='rgb('+(52+148*t)+','+(71+169*t)+','+(98+157*t)+')'
     g.fill()
     if(key===pick.value){
      g.lineWidth=4
      g.strokeStyle='#FFD447'
      g.stroke()
     }
    }
   }
   const r=rows.get(pick.value)
   card.querySelector('output').textContent=r?
    'I '+r.I.toFixed(2)+' ± '+r.sigma.toFixed(2)+' · I/σ '+r.ratio.toFixed(2)+' · n '+r.n:'Unmeasured'
  }
 }
 for(const {canvas} of cards){
  canvas.onclick=e=>{
   const h=Math.round((960*e.offsetX/canvas.clientWidth-480)/step)
   const l=Math.round((480-960*e.offsetY/canvas.clientHeight)/step)
   const key=[h+','+l,(-h)+','+(-l)].find(k=>keys.has(k))
   if(key){pick.value=key;update()}
  }
 }
 pick.onchange=highlight.onchange=update
 update()
}
