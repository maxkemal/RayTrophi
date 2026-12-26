import {mkdirSync,writeFileSync} from 'node:fs'
import {registerHooks} from 'node:module'
import {pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
const root = resolve(process.argv[2])
const three = pathToFileURL(resolve('tests/vegetation_fixtures/local/upstream/three/build/three.module.js')).href
registerHooks({resolve(s,c,next) {
  return s === 'three' ? {url:three,shortCircuit:true} : next(s,c)
}})
const {grow} = await import(pathToFileURL(resolve(root,'src/grow.js')))
const {rules} = await import(pathToFileURL(resolve(root,'src/rules.js')))
const views = [0,45,90,135]
const size = 32
function mask(points, angle, frame) {
  const a = Math.cos(angle*Math.PI/180), b = Math.sin(angle*Math.PI/180)
  const projected = []
  let lo = Infinity, hi = -Infinity, bottom = Infinity, top = -Infinity
  for(let i=0;i<points.length;i+=3) {
    const x = points[i]*a + points[i+2]*b, y = points[i+1]
    lo = Math.min(x,lo)
    hi = Math.max(x,hi)
    bottom = Math.min(y,bottom)
    top = Math.max(y,top)
    projected.push(x,y)
  }
  const [x0,x1,y0,y1] = frame ?? [lo,hi,bottom,top]
  const result = new Set()
  for(let i=0;i<projected.length;i+=2) {
    const x = Math.floor((projected[i]-x0)/(x1-x0)*size)
    const y = Math.floor((projected[i+1]-y0)/(y1-y0)*size)
    result.add(32*Math.max(0,Math.min(31,y))+Math.max(0,Math.min(31,x)))
  }
  return {result,frame:[x0,x1,y0,y1]}
}
for(const species of ['Scots Pine','English Oak','Sitka Spruce']) {
  const tree = grow(rules({species,seed:1}))
  const {wood,foliage,leaves} = tree
  const p = wood.attributes.position.array, q = foliage.attributes.position.array
  const rgb = foliage.attributes.color?.array
  if(q.length !== leaves*18) throw Error('Unexpected leaf grid')
  const grids = wood.lodGrids, links = foliage.rigLinks
  if (process.argv[3]) {
    const dir = resolve(process.argv[3],species.toLowerCase().replaceAll(' ', '_'))
    mkdirSync(dir,{recursive:true})
    const branchRanges = []
    let start = 0
    for (let i=0;i<grids.length;i+=3) {
      const end = start+(grids[i]+1)*(grids[i+1]+1)
      branchRanges.push({id:i/3,vertices:[start,end]})
      start = end
    }
    const lod0 = {branchRanges,leafOwners:Array.from(links)}
    for (const [name,g] of [['bark',wood],['leaf',foliage]]) {
      lod0[name] = g.index.count/3
      writeFileSync(resolve(dir,'lod0_'+name+'.position.bin'),g.attributes.position.array)
      writeFileSync(resolve(dir,'lod0_'+name+'.index.bin'),g.index.array)
    }
    writeFileSync(resolve(dir,'seed1_geometry.json'),JSON.stringify({lod0}))
  }
  const points = [...p,...q], frames = views.map(v=>mask(points,v))
  const mean = ids => [0,1,2].map(k=>ids.reduce((sum,i)=>sum+rgb[i*18+k],0)/ids.length)
  const initial = rgb && mean(Array.from({length:leaves},(_,i)=>i))
  for(const keep of [0.5,0.2,0.05]) {
    const factor = Math.max(.1,keep*.5), step = Math.sqrt(factor)
    let first = 0, triangles = 0, lost = 0, rootRadius
    const alive = [], out = []
    for(let i=0;i<grids.length;i+=3) {
      const rows = grids[i], cols = grids[i+1], level = grids[i+2]
      const parent = wood.rigLinks[i]
      const k = first*3, j = (first+Math.floor(cols/2))*3
      const radius = Math.hypot(p[k]-p[j],p[k+1]-p[j+1],p[k+2]-p[j+2])/2
      if(!i) rootRadius = radius
      const retained = (i===0 || parent<0 || alive[parent]) &&
          (level<3 || factor >= .12 || (i/3*.754877666)%1 >= .06 || radius >= rootRadius*.015)
      alive.push(retained)
      if(retained) {
        const h = Math.min(rows,Math.max(2,Math.round(rows*step)))
        const w = Math.min(cols,Math.max(3,Math.round(cols*step)))
        triangles += h*w*2
        for(let r=0;r<=h;r++) for(let c=0;c<=w;c++) {
          const v = (first + Math.round(r*rows/h)*(cols+1) + Math.round(c*cols/w))*3
          out.push(p[v],p[v+1],p[v+2])
        }
      } else lost++
      first += (rows+1)*(cols+1)
    }
    const selected = []
    const share = Math.min(1,1.3*factor**.65)
    for(let i=0;i<leaves;i++) {
      if(!alive[links[2*i]]) continue

      if((i*.61803398875)%1 < share) {
        selected.push(i)

      }
    }
    const scale = Math.min(1.6,(leaves/selected.length)**.4)
    for(const i of selected) {
      const base = i*18
      for(const v of [0,2,5,3]) for(let k=0;k<3;k++) {
        const pivot = q[base+3+k]
        out.push(pivot+(q[base+3*v+k]-pivot)*scale)
      }
    }
    triangles += selected.length*2
    const iou = views.map((v,i)=>{
      const a=frames[i].result,b=mask(out,v,frames[i].frame).result
      const union=new Set([...a,...b]).size
      return ((a.size+b.size-union)/union).toFixed(4)
    })
    const delta = rgb && Math.max(...mean(selected).map((c,k)=>Math.abs(c/initial[k]-1)))
    if (selected.some(i=>!alive[links[2*i]])) throw Error("orphan leaf")
    if (!rgb || delta >= .05 || Math.min(...iou) < (keep === .5 ? .94 : .88)) {
      throw Error("coverage or color regression: " + species)
    }
    console.log(species,keep,triangles,lost,selected.length,iou.join(' '),delta,triangles*5000)
  }
}
