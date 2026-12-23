import cv2,numpy as np,sys
cid=sys.argv[1];r=[]
for v in sys.argv[2].split(','):
    l=cv2.imread(f'work/{cid}/v_{v}.png',-1).astype(np.float32);t=np.full((443,443,3),(150,140,120),np.float32);t=t*(1-l[...,3:]/255)+l[...,:3]*l[...,3:]/255
    t=np.ascontiguousarray(np.clip(cv2.resize(t,(886,886),interpolation=cv2.INTER_CUBIC),0,255).astype(np.uint8))
    for k in range(0,443,20):
        c=(0,255,255) if k%100==0 else (90,90,90);cv2.line(t,(k*2,0),(k*2,886),c,1);cv2.line(t,(0,k*2),(886,k*2),c,1)
        if k%100==0:cv2.putText(t,str(k),(k*2+2,12),0,.4,(0,255,255),1);cv2.putText(t,str(k),(2,k*2+12),0,.4,(0,255,255),1)
    cv2.putText(t,v,(840,30),0,.8,(255,255,255),2);r.append(t[0:600,200:700] if len(sys.argv)>3 else t)
cv2.imwrite(f'work/{cid}/grid.jpg',np.hstack(r).astype(np.uint8),[1,88])
