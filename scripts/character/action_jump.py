import sys,json,numpy as np; sys.path.insert(0,sys.argv[1]+'/scripts/character')
import rig_motion as rm, rig_actions as ra
out={}
for sp in sys.argv[3:]:
    rig=rm.Rig(json.loads((rm.ASSETS/f'rigs/{sp}.json').read_text(encoding='utf8')))
    for n,a in ra.actions(rig).items():
        fr=ra.solve(rig,a); J=[j for j in rig.names if any(j.endswith(x) for x in('.lower','.wrist','.toe','.tip')) and ('front' in j or 'hind' in j)]
        q=np.array([[f['pos'][j] for j in J] for f in fr]); d=np.linalg.norm(q[2:]-2*q[1:-1]+q[:-2],axis=2)*1000
        i=np.unravel_index(d.argmax(),d.shape); out[sp+' '+n]=(round(float(d.max()),1),J[i[1]],int(i[0]+1))
json.dump(out,open(sys.argv[2],'w'))
