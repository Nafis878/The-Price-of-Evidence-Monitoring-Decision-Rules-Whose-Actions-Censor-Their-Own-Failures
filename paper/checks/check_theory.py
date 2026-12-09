import numpy as np
eps=0.1
def kl(m,e): return m*np.log(m/e)+(1-m)*np.log((1-m)/(1-e))
# Thm 7 bound
for mu in (0.15,0.2,0.25,0.3,0.4,0.5):
    print("bound",mu, round(mu*np.log(1/0.05)/kl(mu,eps),3), "KL",round(kl(mu,eps),4))
# grid loss (Thm 8c)
g=np.geomspace(0.02,0.5,20); print("grid ratio",g[1]/g[0])
def growth(b,mu): return mu*np.log(1+b*(1-eps))+(1-mu)*np.log(1-b*eps)
mus=np.linspace(eps+0.02*(1-eps),eps+0.5*(1-eps),20001)
worst=0;arg=None
for mu in mus:
    bs=g/eps   # b_k = g_k/eps  (lambda_k/p)
    best=max(growth(b,mu) for b in bs)
    loss=1-best/kl(mu,eps)
    if loss>worst: worst,arg=loss,mu
print("eta max (coarse grid; exact value from check_delta.py)",worst,"at mu",arg,"1/(1-d)",1/(1-worst), "mu range",mus[0],mus[-1])
# also nearest-grid (not best) choice
worst2=0
for mu in mus:
    bstar=(mu-eps)/(eps*(1-eps)); k=np.argmin(np.abs(np.log(g/eps)-np.log(bstar)))
    loss=1-growth(g[k]/eps,mu)/kl(mu,eps); worst2=max(worst2,loss)
print("eta, bet at the nearest grid point",worst2)
# plain IPCW growth = KL(p mu || p eps) vs p KL
lo,hi=1,0
for p in np.linspace(0.1,0.3,21):
    for mu in np.linspace(0.2,0.4,21):
        # numeric max over lambda in [0, 0.5/eps]
        lam=np.linspace(0,0.5/eps,200001)[1:]
        gr=p*mu*np.log(1+lam*(1/p-eps))+(1-p*mu)*np.log(1-lam*eps)
        num=gr.max(); cf=kl(p*mu,p*eps)
        assert abs(num-cf)<1e-6,(p,mu,num,cf)
        l=1-cf/(p*kl(mu,eps)); lo=min(lo,l);hi=max(hi,l)
print("plain IPCW loss range",lo,hi)
# mu/KL decreasing
for e in (.01,.05,.1,.2,.3):
    m=np.linspace(e+1e-4,1-1e-6,200000); r=m/kl(m,e); print(e,"decreasing",bool(np.all(np.diff(r)<0)))
# start weights
n=np.arange(2,10**6+1,dtype=float); c=1/(np.sum(1/(n*np.log(n)**2))+1/np.log(10**6))
w1=c/(2*np.log(2)**2); print("c",c,"w1",w1,"log(2K/w1)",np.log(40/w1), "overshoot",np.log(1+0.5*(1-eps)/eps))
for nu in (100,500,2000,8000):
    print(nu, "log 1/w_nu", np.log((nu+1)*np.log(nu+1)**2/c))
# CP
print("CP 0/5400",1-0.05**(1/5400),"0/1800",1-0.05**(1/1800), "1000/1000 lower",0.025**(1/1000), 0.05**(1/1000))
import math
print("min n", math.ceil(math.log(0.1)/math.log(0.9)), math.ceil(math.log(0.05)/math.log(0.95)))
print("ratios 11.7/8.111",11.7/8.111, 6.0/3.85)
