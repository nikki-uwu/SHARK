"""Adapted from SHARK_IMU_Microscope/ChatGPT-version/scripts/tree/scratch/
nikki_scope_22/scope17/physicallegs/fit.py. The model uses the same sparse
constrained pose fit with per-capture SHARK v4.0 dimensions and no new strap solve.
One ground plane per capture. The viewer never sends poses back to calibration.
"""
import numpy as np
from scipy import sparse as sp
from scipy.spatial.transform import Rotation as RR
from scipy.signal import butter,sosfiltfilt
norm=lambda x:np.linalg.norm(x,axis=-1)
mul=lambda A,v:np.einsum('...ij,...j->...i',A,v)
def rot(x):return RR.from_rotvec(x.reshape(-1,3)).as_matrix().reshape(x.shape[:-1]+(3,3))
def trans(M):return M.swapaxes(-1,-2)
def skew(v):
 a,b,c=np.moveaxis(v,-1,0);d=np.zeros_like(a);return np.stack([d,-c,b,c,d,-a,-b,a,d],axis=-1).reshape(v.shape[:-1]+(3,3))
def lp(x,f=3.5):return sosfiltfilt(butter(3,f,fs=100,output='sos'),x,axis=0)
def dd(x,f=3.5):return np.gradient(np.gradient(lp(x,f),.01,axis=0),.01,axis=0)
def rms(x):return np.sqrt(np.mean(np.sum(x*x,axis=-1)))

def chain(head,M,coef):return head[:,None]+np.einsum('ntij,ktj->nki',M,coef,optimize=True)
def R0(z):
 return np.concatenate([z['R'][:,:7],z['optR'][:,:1]],axis=1)

def diagblocks(A):
 n=A.shape[0]
 return sp.bsr_matrix((A,np.arange(n,dtype='i'),np.arange(n+1,dtype='i')),shape=(n*A.shape[1],n*A.shape[2])).tocsr()
def fit(z, C, fixed_pivot_y, iters=12):
 init = None; mount = np.zeros((8,3)); motion = None; accwt = 1; omit = None; reg = 1.; free=False
 m=z['active']; n=sum(m);M0=R0(z)[m]; hd=z['head'][m]
 if motion is None:motion=np.zeros((n,2,3))

 # Optical-to-neck lever is a rotated rigid offset. Headset position remains measured.
 target=chain(hd,M0@rot(mount),C)
 stand=z['stand'][m]
 pivot0=target[stand,7:].mean(0)
 # Shared anchors estimated in the fit, with the opening positions as weak location prior.
 sigma=np.radians(np.array([1.5,1.5,1.35,1.5,1.5,.9,.9,2.5]))
 sigma[7]=.003
 sigma/=reg
 D0=sp.diags(np.repeat(1/sigma,3))
 D1=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n))
 D2=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n))
 A=sp.kron(D2*10000,sp.eye(21),format='csr')
 # Angular deviations get an amplitude and a velocity/curvature prior.
 K=sp.kron(sp.eye(n)+(D1.T@D1)*12+(D2.T@D2)*18,D0@D0,format='csr')
 measured=z['meas'][m][1:-1,:7]
 usable=z['valid'][m][1:-1,:7]&z['optvalid'][m][1:-1,:1]
 if omit is not None:usable &= ~omit[m][1:-1]
 weights=usable[:,:,None]*accwt/np.array([.15,.18,.18,.23,.23,.09,.09])[None,:,None]
 weights=np.broadcast_to(weights,measured.shape)
 M=(M0@rot(mount)) if init is None else init[0].copy()
 dh=np.zeros((n,3)) if init is None else init[1].copy()
 anchor=chain(hd,M,C)[stand,7:].mean(0)
 P=np.eye(6);P[4]=0;P[1]=0
 anchor[:,1]=fixed_pivot_y
 flag=z['contact'][m]
 release=sp.diags(np.repeat((~flag).astype(float),6),format='csr')
 G=sp.kron(flag[:,None].astype(float),P,format='csr')
 prior=(P.T@P+np.eye(6)*1.e-6)*n*.08/.015**2
 logs=[]
 for it in range(iters):
  pos=chain(hd+dh,M,C)
  c=(pos[:,7:]-anchor-motion)*flag[:,None,None]
  # derivatives under right increments, evaluated at actual rotations
  J=-(M[:,None]@skew(C)[None]).transpose(0,1,3,2,4).reshape(n,27,24)
  J[:,:,-3:]=np.tile(np.eye(3),(9,1))
  jc=diagblocks(J[:,21:]*flag[:,None,None]);jp=diagblocks(J[:,:21])
  Ja=A@jp
  ra=(np.diff(pos[:,:7],2,axis=0)*1e4-measured)
  WJa=Ja.multiply(weights.reshape(-1,1)).tocsr()
  WJa.eliminate_zeros()
  dev=RR.from_matrix((trans(M0@rot(mount))@M).reshape(-1,3,3)).as_rotvec().reshape(-1)
  # sparse KKT, equality holds through the actual nonlinear chain after convergence
  dev.reshape(n,24)[:,-3:]=dh
  H=K+WJa.T@WJa
  grad=K@dev+WJa.T@(ra*weights).ravel()
  system=sp.bmat([[H,jc.T,None],[jc,release,-G],[None,-G.T,sp.csr_matrix(prior)]],format='csc')
  rhs=-np.r_[grad,c.ravel(),n*.08/.015**2*(P.T@(anchor-pivot0).ravel())]
  # Banded ordering (local unknowns and equalities) then six global site parameters.
  perm=np.r_[np.column_stack([np.arange(24*n).reshape(n,-1),24*n+np.arange(6*n).reshape(n,-1)]).ravel(),30*n+np.arange(6)]
  from scipy.sparse.linalg import splu
  mat=system[perm,:][:,perm].tocsc()
  sol=np.empty_like(rhs)
  if free:
   sol[:]=0
   sol[:24*n]=splu(H.tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0,options=dict(Equil=True)).solve(-grad)
  else:sol[perm]=splu(mat,permc_spec='NATURAL',diag_pivot_thresh=0,options=dict(Equil=True)).solve(rhs[perm])
  d=sol[:24*n].reshape(n,8,3)
  anchor+=(P@sol[-6:]).reshape(2,3)
  dh+=d[:,7];d[:,7]=0
  M=M@rot(d)
  if free:anchor=chain(hd+dh,M,C)[stand,7:].mean(0)
  err=norm(chain(hd+dh,M,C)[:,7:]-anchor-motion)[flag].max()
  logs.append([it,float(err),float(norm(d).max()),float(rms(ra[usable]))])
  if (free or err<1e-8) and norm(d).max()<2e-4:break
 return M,anchor,logs,dh
