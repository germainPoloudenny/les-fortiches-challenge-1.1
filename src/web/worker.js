let run
async function request(path,body) {
  const response=await fetch(path,{method:'POST',headers:{'X-Local-App':'1'},body})
  if (!response.ok) throw Error(await response.text())
  return response
}
self.onmessage=async({data})=>{
  try {
    if(data.frame!==undefined){
      const response=await request('pixels/'+run,data.frame)
      postMessage({frame:data.frame,pixels:await response.text()})
    } else if(data.local!==undefined){
      postMessage({stage:'Indexing 664 images locally (archive read in place)'})
      const response=await request('index-local',data.local)
      const result=await response.json()
      run=result.run
      postMessage({result})
    } else {
      postMessage({stage:data.file?'Indexing 664 images locally':'Indexing 24 simulated images'})
      const response=await request(data.file?'index':'demo',data.file)
      const result=await response.json()
      run=result.run
      postMessage({result})
    }
  } catch(error) {
    postMessage({error:error.message})
  }
}
