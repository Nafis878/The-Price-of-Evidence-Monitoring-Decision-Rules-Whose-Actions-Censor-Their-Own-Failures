import numpy as np
eps=0.1
def kl(m,e): return m*np.log(m/e)+(1-m)*np.log((1-m)/(1-e))
g=np.geomspace(0.02,0.5,20); B=g/eps
def loss(mu):
    gr=mu*np.log(1+B*(1-eps))+(1-mu)*np.log(1-B*eps)
    return 1-gr.max()/kl(mu,eps)
mus=np.linspace(0.118,0.55,2_000_001)
L=np.array([loss(m) for m in mus[::20]])
ms=mus[::20]
print("eta max",L.max(),"at",ms[L.argmax()],"1/(1-eta)",1/(1-L.max()))
# local maxima list
idx=[i for i in range(1,len(L)-1) if L[i]>L[i-1] and L[i]>L[i+1]]
for i in idx: print(round(ms[i],5), round(L[i],6))
print("edge",loss(0.118),loss(0.55))
# high precision at the max
