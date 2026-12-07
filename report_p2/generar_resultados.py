"""Genera las tablas y figuras de la memoria desde los resultados originales.
Uso: python generar_resultados.py /ruta/a/resultados/mapas
"""
import sys, json, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); out=Path(__file__).resolve().parent
F=out/'figuras'; T=out/'tablas'; F.mkdir(exist_ok=True); T.mkdir(exist_ok=True)
D={}
for d in sorted(root.iterdir()):
 if not (d/'resumen.json').exists():continue
 s=json.loads((d/'resumen.json').read_text()); p=np.load(d/'mapa_ocupacion.npy'); o=np.load(d/'observadas.npy'); r=s['resolucion_m']; rows=list(csv.DictReader((d/'trayectoria.csv').open())); dm=np.array([float(x['d_min']) for x in rows]); crit=dm<.08
 assert (int(o.sum()),int((p<=.35).sum()),int((p>=.65).sum()),len(rows),int(np.sum(crit & ~np.r_[False,crit[:-1]])))==tuple(s[k] for k in ('celdas_observadas','celdas_libres','celdas_ocupadas','barridos','casi_choques'))
 for k in ('observadas','libres','ocupadas'):assert abs(s[f'area_{k}_m2']-s[f'celdas_{k}']*r*r)<.000051
 if (d/'visitas.npy').exists():
  v=np.load(d/'visitas.npy'); assert (np.count_nonzero(v),v.sum(),v.sum()-np.count_nonzero(v))==tuple(s[k] for k in ('celdas_visitadas','entradas_celdas','revisitas'))
 s['dmin']=float(dm.min()); D[d.name]=s

def fmt(v,n=2):return f'{v:.{n}f}'.replace('.',',')
def row(*vals):return ' & '.join(map(str,vals))+r' \\'+'\n'
def save(name,lines):(T/(name+'.tex')).write_text(''.join(lines)+r'\bottomrule'+'\n')
for scene in ('simple','laberinto'):
 names=[scene+'_reactivo_final_120s',scene+'_memoria_v25_120s',scene+'_memoria_v2_120s',scene+'_hibrido_120s']; labels=['Reactivo','Memoria V1','Memoria V2','Híbrido']; lines=[]
 for label,n in zip(labels,names):
  s=D[n];lines.append(row(label,s['celdas_observadas'],fmt(s['area_observadas_m2'],4),fmt(s['distancia_odometrica_m']),s['revisitas'],fmt(100*s['tasa_revisitas']),s['activaciones_escape'],s['giros_exploracion'],fmt(s['dmin'],3)))
 save(scene,lines)
save('velocidad',[row(scene.capitalize(),fmt(D[n]['v_base'],1),D[n]['celdas_observadas'],fmt(D[n]['area_observadas_m2'],4),D[n]['activaciones_escape'],fmt(D[n]['dmin'],3)) for scene in ('simple','laberinto') for n in (scene+'_rt_v15_120s',scene+'_rt_v25_120s')])
save('resolucion',[row(str(round(D[n]['resolucion_m']*100)),D[n]['celdas_observadas'],fmt(D[n]['area_observadas_m2'],4),fmt(D[n]['area_libres_m2'],4),fmt(D[n]['area_ocupadas_m2'],4),D[n]['maniobras_por_estancamiento']) for n in ('laberinto_hibrido_120s','laberinto_hibrido_res10_120s','laberinto_hibrido_res20_120s')])
save('largo',[row(label,s['celdas_observadas'],fmt(s['area_observadas_m2'],4),fmt(s['distancia_odometrica_m']),s['celdas_visitadas'],s['revisitas'],fmt(100*s['tasa_revisitas']),s['activaciones_escape'],fmt(s['dmin'],3)) for label,s in [('Reactivo',D['laberinto_reactivo_300s']),('Híbrido',D['laberinto_hibrido_300s'])]])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def curves(names,labels,filename):
 fig,ax=plt.subplots(figsize=(7,3.2))
 for n,l in zip(names,labels):
  with (root/n/'trayectoria.csv').open() as f:
   data=list(csv.DictReader(f)); t=[float(x['t']) for x in data]; a=[int(x['celdas_observadas'])*D[n]['resolucion_m']**2 for x in data]
  ax.plot(t,a,label=l,lw=1.5)
 ax.set(xlabel='Tiempo simulado (s)',ylabel='Área observada (m²)');ax.legend(loc='lower right',ncol=2,fontsize=9);ax.grid(alpha=.22);fig.tight_layout();fig.savefig(F/(filename+'.pdf'));plt.close(fig)
for scene in ('simple','laberinto'):
 curves([scene+'_reactivo_final_120s',scene+'_memoria_v25_120s',scene+'_memoria_v2_120s',scene+'_hibrido_120s'],['Reactivo','Memoria V1','Memoria V2','Híbrido'],scene+'_curvas')
curves(['laberinto_reactivo_300s','laberinto_hibrido_300s'],['Reactivo','Híbrido'],'largo_curvas')
def maps(names,labels,filename):
 data=[]; bounds=[]
 for n in names:
  d=root/n;p=np.load(d/'mapa_ocupacion.npy'); o=np.load(d/'observadas.npy');m=json.loads((d/'mapa_metadata.json').read_text());r=m['resolution'];ox,oy=m['origin'];fy,cx=np.where(o);bounds.append((ox+cx.min()*r,ox+(cx.max()+1)*r,oy+fy.min()*r,oy+(fy.max()+1)*r)); tr=np.array([(float(x['x_odo']),float(x['y_odo'])) for x in csv.DictReader((d/'trayectoria.csv').open())]);data.append((p,(ox,ox+p.shape[1]*r,oy,oy+p.shape[0]*r),tr))
 b=np.array(bounds);xlim=(b[:,0].min()-.25,b[:,1].max()+.25);ylim=(b[:,2].min()-.25,b[:,3].max()+.25)
 fig,axs=plt.subplots(1,len(data),figsize=(7.1,4.0 if len(data)==2 else 3.65),sharex=True,sharey=True,squeeze=False)
 for ax,(p,extent,tr),l in zip(axs[0],data,labels):
  ax.imshow(p,cmap='gray_r',vmin=0,vmax=1,origin='lower',extent=extent,interpolation='nearest');ax.plot(tr[:,0],tr[:,1],lw=.8,color='#185a91');ax.scatter(*tr[0],s=15,color='#185a91');ax.scatter(*tr[-1],s=24,marker='x',color='#d97b16');ax.set(xlim=xlim,ylim=ylim,title=l,xlabel='x (m)');ax.tick_params(labelsize=8);ax.set_aspect('equal')
 axs[0,0].set_ylabel('y (m)');fig.tight_layout(pad=.5);fig.savefig(F/(filename+'.png'),dpi=200);plt.close(fig)
for scene in ('simple','laberinto'):maps([scene+'_reactivo_final_120s',scene+'_hibrido_120s'],['Reactivo','Híbrido'],scene+'_mapas')
maps(['laberinto_hibrido_120s','laberinto_hibrido_res10_120s','laberinto_hibrido_res20_120s'],['5 cm','10 cm','20 cm'],'resolucion_mapas')
maps(['laberinto_reactivo_300s','laberinto_hibrido_300s'],['Reactivo','Híbrido'],'largo_mapas')
# Exportar también el inventario completo para auditoría.
keys=['experimento']+sorted(set().union(*(s.keys() for s in D.values())))
with (out/'resultados_verificados.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(dict(experimento=n,**s) for n,s in D.items())
print('Verificados',len(D),'experimentos')
