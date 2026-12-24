import numpy as np, trimesh, sys
from PIL import Image
D='out'; key='hallu__mug__000000'
W,H=1024,768; f=(W/2)/np.tan(np.radians(30)); K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1.]])
img=np.asarray(Image.open('grasp_kontext.png').convert('RGB')).astype(float)
def load(p):
    m=trimesh.load(p,process=False,force='mesh'); return m
def splat(meshes,K,H,W,R=np.eye(3),t=np.zeros(3),light=np.array([0.3,-0.5,-1.0])):
    z=np.full((H,W),np.inf); col=np.zeros((H,W,3))
    light=light/np.linalg.norm(light)
    for m,c in meshes:
        P,fi=trimesh.sample.sample_surface(m, 600000, seed=0); N=m.face_normals[fi]
        P=P@R.T+t; N=N@R.T
        uv=P@K.T; u=(uv[:,0]/uv[:,2]).astype(int); v=(uv[:,1]/uv[:,2]).astype(int)
        ok=(u>=0)&(u<W)&(v>=0)&(v<H)&(P[:,2]>0)
        sh=0.35+0.65*np.abs(N@light)
        for du in (0,1):
            for dv in (0,1):
                uu,vv=np.clip(u+du,0,W-1),np.clip(v+dv,0,H-1)
                o=np.argsort(-P[:,2]); o=o[ok[o]]
                upd=P[o,2]<z[vv[o],uu[o]]
                # far-first ordering: later writes are nearer
                z[vv[o],uu[o]]=np.minimum(z[vv[o],uu[o]],P[o,2])
                col[vv[o],uu[o]]=np.where((P[o,2]<=z[vv[o],uu[o]])[:,None], sh[o,None]*np.array(c), col[vv[o],uu[o]])
    return z,col
HC=np.array([235,190,150.]); OC=np.array([90,140,230.])
panels=[]
for s in (0,1,2):
    hand=load(f'{D}/fits/{key}__hand__wild_s{s}_mano.ply'); obj=load(f'{D}/eval/meshes/{key}__obj__wild_s{s}.ply')
    # overlay
    z,col=splat([(obj,OC),(hand,HC)],K,H,W)
    m=np.isfinite(z); ov=img.copy(); ov[m]=0.25*ov[m]+0.75*col[m]
    # side view: rotate 90 deg about vertical axis through the pair centre
    cen=np.concatenate([hand.vertices,obj.vertices]).mean(0)
    views=[]
    for ang in (-90,0):  # side (from left) and top-down
        if ang==-90: R=trimesh.transformations.rotation_matrix(np.radians(90),[0,1,0])[:3,:3]
        else: R=trimesh.transformations.rotation_matrix(np.radians(-80),[1,0,0])[:3,:3]
        t=-cen@R.T+np.array([0,0,0.45])
        Ks=np.array([[900,0,256],[0,900,256],[0,0,1.]])
        z2,c2=splat([(obj,OC),(hand,HC)],Ks,512,512,R,t)
        im=np.full((512,512,3),255.); mm=np.isfinite(z2); im[mm]=c2[mm]; views.append(im)
    crop=ov[360:660,520:1000]
    crop=np.asarray(Image.fromarray(crop.astype(np.uint8)).resize((683,427)))
    side=np.asarray(Image.fromarray(views[0].astype(np.uint8)).resize((427,427)))
    top=np.asarray(Image.fromarray(views[1].astype(np.uint8)).resize((427,427)))
    panels.append(np.concatenate([crop,side,top],1))
    # contact / penetration of MANO fit vs predicted object
    from scipy.spatial import cKDTree
    Os=trimesh.sample.sample_surface(obj,400000,seed=1)[0]; dist=cKDTree(Os).query(hand.vertices)[0]
    try:
        inside=obj.contains(hand.vertices)
    except Exception:
        inside=np.zeros(len(dist),bool)
    sd=np.where(inside,dist,-dist)
    print(f's{s}: hand verts within 3mm of object {(np.abs(sd)<0.003).sum()}, within 6mm {(np.abs(sd)<0.006).sum()}, max penetration {max(sd.max(),0)*1000:.1f} mm, penetrating verts {(sd>0.001).sum()}, nearest gap {np.abs(sd).min()*1000:.1f} mm')
    ext=obj.bounds[1]-obj.bounds[0]; print('   obj extent mm',(ext*1000).round(0),' hand extent mm',((hand.bounds[1]-hand.bounds[0])*1000).round(0))
out=np.concatenate(panels,0)
Image.fromarray(np.concatenate([out],0).astype(np.uint8)).save('hallu_result.jpg',quality=90)
