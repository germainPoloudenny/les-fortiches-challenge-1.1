const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const read=name=>fs.readFileSync('src/web/'+name,'utf8')
const data=JSON.parse(read('structure.json'))
const hkl=JSON.parse(read('reference.json')).hkl
let release
const ctx=vm.createContext({
 crypto:require('node:crypto').webcrypto,TextEncoder,
 post:async()=>({available:true,instructions:'INS'}),
 Option:class {},
 molecularAxes:()=>({}),
 ResizeObserver:class {observe(){}},
 fetch:()=>new Promise(resolve=>{release=()=>resolve({ok:true,json:async()=>data})})
})
vm.runInContext(read('structure.js'),ctx)
async function run(){
 const verified=await ctx.verifyStructure(data,hkl)
 assert.equal(verified.atoms.length,13)
 assert.equal(verified.rms.toFixed(3),'0.116')
 await assert.rejects(ctx.verifyStructure(data,hkl+' '),/No precomputed/)
 const altered=JSON.parse(JSON.stringify(data))
 altered.atoms[0].xyz[0]+=0.01
 await assert.rejects(ctx.verifyStructure(altered,hkl),/Inconsistent/)
 const controls={}
 const viewer=ctx.createStructureViewer(id=>controls[id]??={
  rows:[],replaceChildren(){this.rows=[]},append(){},
  insertRow(){const row={insertCell(){return {}},setAttribute(){}}
   this.rows.push(row);return row}
 })
 const pending=viewer.bind(hkl,'reference')
 await viewer.bind(hkl,'demo')
 const title=controls.structure.title
 release()
 await pending
 assert.equal(controls.structure.disabled,true)
 assert.equal(controls.structure.title,title)
 ctx.fetch=async()=>({ok:true,json:async()=>data})
 await viewer.bind(hkl,'reference')
 assert.equal(controls.atomRows.rows.length,13)
 assert.equal(controls.validationType.textContent,'Precomputed validation')
 ctx.post=async(path,key)=>{
  assert.equal(path,'solve')
  assert.equal(key,'reference')
  return {model:data,files:{'input.log':'finished'}}
 }
 await controls.solve.onclick()
 assert.equal(controls.validationType.textContent,'Local SHELXT validation')
 assert.equal(controls.atomRows.rows.length,13)
 assert.equal(controls.logText.textContent,'finished')
 ctx.post=async()=>({model:null,status:'no_solution',files:{}})
 await controls.solve.onclick()
 assert.equal(controls.overlayWorkspace.hidden,true)
 assert.equal(controls.atomRows.rows.length,0)
 assert.equal(controls.showLog.disabled,true)
 ctx.post=async()=>({available:false,instructions:'INS'})
 await viewer.bind(hkl+' ','local','id')
 assert.equal(controls.solve.disabled,true)
 assert.equal(controls.saveFile.disabled,false)
 assert.equal(controls.overlayWorkspace.hidden,true)
 ctx.post=async()=>({available:true,instructions:'INS'})
 await viewer.bind(hkl,'local','id')
 ctx.post=()=>new Promise(resolve=>{release=()=>resolve({model:data,files:{}})})
 const late=controls.solve.onclick()
 await viewer.bind(hkl,'demo')
 release()
 await late
 assert.equal(controls.overlayWorkspace.hidden,true)
 assert.equal(controls.solve.disabled,true)
}
run().catch(e=>{console.error(e);process.exitCode=1})
