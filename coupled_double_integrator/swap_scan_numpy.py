import numpy as np, itertools, math, sys
N=3; d=0.7; gam=1.0; R=math.sqrt(8); c0=np.array([1.5,1.5]); T=10.0
pairs=[(0,1),(0,2),(1,2)]
def starts(n,seed=12345,std=0.05):
    rng=np.random.default_rng(seed); ang=-2*math.pi*np.arange(N)/N
    z=np.zeros((n,N,4)); z[:,:,0]=c0[0]+R*np.cos(ang); z[:,:,1]=c0[1]+R*np.sin(ang)
    z[:,:,:2]+=std*rng.standard_normal((n,N,2)); return z,ang
def cons(z):
    K=np.zeros((3,6)); rhs=np.zeros(3)
    for k,(i,j) in enumerate(pairs):
        dp=z[i,:2]-z[j,:2]; dv=z[i,2:]-z[j,2:]
        g=2*dp; h=dp@dp-d*d; hd=g@dv
        rhs[k]=2*dv@dv+2*gam*hd+gam**2*h
        K[k,2*i:2*i+2]=-g; K[k,2*j:2*j+2]=g
    return K,rhs
def project(un,K,r):
    if np.all(K@un<=r+1e-12): return un,0
    best=None
    for m in range(1,4):
        for S in itertools.combinations(range(3),m):
            S=list(S); KS=K[S]; G=KS@KS.T
            if np.linalg.matrix_rank(G,tol=1e-9)<m: continue
            lam=np.linalg.solve(G,KS@un-r[S])
            if np.any(lam<-1e-12): continue
            u=un-KS.T@lam
            if np.all(K@u<=r+1e-9):
                if best is None or np.linalg.norm(u-un)<best[2]: best=(u,len(S),np.linalg.norm(u-un))
    if best is None: return un,-1   # infeasible/degenerate
    return best[0],best[1]
def f(z,u): 
    out=np.zeros_like(z); out[:,:2]=z[:,2:]; out[:,2:]=u.reshape(N,2); return out
def rk4(z,u,dt):
    k1=f(z,u);k2=f(z+dt/2*k1,u);k3=f(z+dt/2*k2,u);k4=f(z+dt*k3,u); return z+dt/6*(k1+2*k2+2*k3+k4)
def rollout(z0,tg,filt,kp=1.0,kd=1.5,dt=0.2):
    nt=int(round(T/dt)); z=z0.copy(); mind=1e9; act=np.zeros(nt); fail=0
    for s in range(nt):
        un=(kp*(tg-z[:,:2])-kd*z[:,2:]).reshape(-1)
        if filt:
            K,r=cons(z); u,st=project(un,K,r); act[s]=st>0; fail+=st<0
        else: u=un
        z=rk4(z,u,dt)
        for i,j in pairs: mind=min(mind,np.linalg.norm(z[i,:2]-z[j,:2]))
    err=np.linalg.norm(z[:,:2]-tg,axis=1); sp=np.linalg.norm(z[:,2:],axis=1)
    return mind,err,sp,act,fail
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 48
    Z,ang=starts(n)
    print("rot  | raw min dist (min/median) | filt min dist | active steps (of 50): mean, first..last majority | final err mean/max | stuck | fails")
    for rot in [180,175,170,160,150,135,120,90]:
        a=ang+math.radians(rot); tg=np.stack([c0[0]+R*np.cos(a),c0[1]+R*np.sin(a)],1)
        rm=[];fm=[];err=[];stuck=0;acts=[];fails=0
        for b in range(n):
            m,_,_,_,_=rollout(Z[b],tg,False); rm.append(m)
            m,e,sp,act,fl=rollout(Z[b],tg,True); fm.append(m);err.append(e);acts.append(act);fails+=fl
            stuck+=np.any((e>0.3)&(sp<0.05))
        A=np.mean(acts,0); maj=np.where(A>0.5)[0]
        print(f"{rot:4d} | {min(rm):.3f}/{np.median(rm):.3f} | {min(fm):.3f} (safe {np.mean(np.array(fm)>=d-1e-9):.2f}) | {A.sum():.1f} steps, maj {('-' if len(maj)==0 else f'{maj.min()*0.2:.1f}-{(maj.max()+1)*0.2:.1f}s')} | {np.mean(err):.3f}/{np.max(err):.3f} | {stuck/n:.2f} | {fails}")
