"""Walk cycle from normal human gait curves (hip, knee, ankle vs % of cycle), then the planted foot is pinned to the floor."""
import numpy as np,math
T1,T2,AH,HEEL,BALL=102.,78.,20.,-12.,25.       # thigh, shin, ankle height, heel/ball offsets (art px)
V=265.;TO=.62;M=480;t=np.arange(M)/M
def curve(p,v):
    from numpy import interp
    P=np.array(p,float)/100;x=np.concatenate([P-1,P,P+1]);y=np.tile(np.array(v,float),3);c=interp(t,x,y)
    k=np.exp(-.5*(np.arange(-12,13)/6.)**2);k/=k.sum();return np.convolve(np.tile(c,3),k,'same')[M:2*M]
hip=curve([0,10,20,30,40,50,60,70,80,90],[28,25,16,7,-2,-10,-6,12,25,30])
kn=curve([0,8,15,20,30,40,50,60,70,75,80,90,96],[5,15,19,17,10,6,12,35,60,60,51,20,5])
ank=curve([0,6,12,20,30,45,50,58,63,70,80,90],[0,-6,-2,3,7,11,8,-12,-18,-9,0,1])
pit=hip-kn+ank
flat=lambda a,b,x:np.clip((x-a)/(b-a),0,1)
s=np.where(t<.10,1-flat(0,.10,t)**.8,np.where(t<.36,0,flat(.36,.44,t)))   # foot is flat on the floor 10-36 %
pit=np.where(t<TO,np.where(t<.36,np.maximum(pit,0),np.minimum(pit,0))*s,pit)
hipH=191+6.5*np.cos(4*np.pi*(t-.31))
prot=5*np.cos(2*np.pi*t)                       # pelvis turn carries the leading hip forward
p0=V*.31-8
def rot(x,y,d):a=np.radians(d);return x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a)
hx,hy=rot(-HEEL,AH,pit);bx,by=rot(-BALL,AH,pit)
sx=np.where(t<.3,p0-V*t+hx,p0-V*t+(BALL-HEEL)+bx);sy=np.where(t<.3,hy,by)
fx=prot+T1*np.sin(np.radians(hip))+T2*np.sin(np.radians(hip-kn));fy=hipH-T1*np.cos(np.radians(hip))-T2*np.cos(np.radians(hip-kn))
i0=int(TO*M);w=np.clip((t-TO)/(1-TO),0,1);e0=(sx[i0-1]-fx[i0-1],sy[i0-1]-fy[i0-1]);e1=(sx[0]-fx[0],sy[0]-fy[0])
ax=np.where(t<TO,sx,fx+e0[0]*(1-w)+e1[0]*w);ay=np.where(t<TO,sy,fy+e0[1]*(1-w)+e1[1]*w)
toe=ay+rot(38,-AH,pit)[1];ay=ay+np.where(t>=TO,np.maximum(0,3*np.sin(np.pi*w)-toe),0)
g=lambda a,p:float(np.interp((p%1)*M,np.arange(M+1),np.append(a,a[0])))
def leg(p):return g(ax,p),g(ay,p),g(pit,p),g(prot,p)
def hiph(p):return g(hipH,p)
if __name__=='__main__':
    D=np.hypot(ax-prot,hipH-ay);print('max reach',D.max()/(T1+T2),'at',t[D.argmax()]);k=180-np.degrees(np.arccos(np.clip((T1**2+T2**2-np.minimum(D,179.9)**2)/(2*T1*T2),-1,1)))
    print('knee deg every 10%',k[::48].round());print('ankle fwd',ax[::48].round(),'up',ay[::48].round(),'toe min',toe.min().round(1))
