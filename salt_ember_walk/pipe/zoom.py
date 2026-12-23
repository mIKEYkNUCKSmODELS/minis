import cv2,numpy as np,sys
import os;R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/out/'
def cells(c,v,idx):
    s=cv2.imread(R+c+'/'+v+'.webp',-1).astype(np.float32);r=[]
    for i in idx:
        q=s[(i//6)*480:(i//6+1)*480,(i%6)*320:(i%6+1)*320];t=np.full((480,320,3),(150,140,120),np.float32);t=t*(1-q[...,3:]/255)+q[...,:3]*q[...,3:]/255;r.append(t[30:470,40:280])
    return np.hstack(r)
c=sys.argv[1];vs=sys.argv[2].split(',');fr=[0,6,12,18] if len(vs)>2 else [0,3,6,9,12,15,18,21]
rows=[np.hstack([cells(c,v,fr) for v in vs[i:i+2]]) if len(vs)>2 else cells(c,vs[i],fr) for i in (range(0,len(vs),2) if len(vs)>2 else range(len(vs)))]
cv2.imwrite(R+c+'/zoom.jpg',np.vstack(rows).astype(np.uint8),[1,88])
