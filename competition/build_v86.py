"""Reconstructed V86 training/inference from original experiment source.
Uses the selected configuration (group_interactions, views missing, weight 1).
Requires the historical V85 predictions; does not train V58 through V85.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr,ndtri,log_ndtr
from scipy.optimize import minimize
from scipy.stats import qmc,norm
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from argparse import ArgumentParser

ROOT = Path(__file__).resolve().parents[1]
parser = ArgumentParser(description="Rebuild the V86 predictions using the saved V85 CSV.")
parser.add_argument("--train", type=Path, default=ROOT / "data/train.csv")
parser.add_argument("--test", type=Path, default=ROOT / "data/test.csv")
parser.add_argument("--base", type=Path, default=ROOT / "competition/submission_v85.csv")
parser.add_argument("--output", type=Path, default=ROOT / "outputs/submission_v86_rebuilt.csv")
args = parser.parse_args()
protected = {path.resolve() for path in (args.train, args.test, args.base, ROOT / "submission.csv")}
if args.output.resolve() in protected:
    parser.error("Choose an output path distinct from the input files and submission.csv.")

tr = pd.read_csv(args.train, dtype={"id": str})
te = pd.read_csv(args.test, dtype={"id": str})
n = len(tr)
y = tr.target.values
x=pd.concat([tr.drop(columns='target'),te],ignore_index=True);x.columns=['id','name','genre','year','indie','team','price','multi','early','controller','langs','size','wish','views','platform','engine','age','eur','gbp','budget']
for c,lo,hi in [('year',2012,2025),('team',1,420),('price',0,65),('langs',1,30),('size',.1,250),('wish',.01,1500),('views',.01,6000)]:x[c]=x[c].where(x[c].between(lo,hi))
for c in ['team','size','wish','views','budget']:x[c]=np.log(x[c])
x['free']=(x.price==0).astype(float).where(x.price.notna());x['year']=x.year-2018
for c in ['genre','engine','age']:x[c]=x[c].fillna('missing').astype(str)
cat=pd.get_dummies(x[['genre','engine','age']],dtype=float)
raw=x.copy();raw['price_tier']=np.select([raw.price==0,raw.price<3.8,raw.price<7.5,raw.price<12.5,raw.price<17.5,raw.price<25,raw.price<35,raw.price<45,raw.price<55],[0,2.99,4.99,9.99,14.99,19.99,29.99,39.99,49.99],default=59.99);raw.loc[raw.price.isna(),'price_tier']=np.nan
raw['lp_tier']=np.log1p(raw.price_tier);g=raw.indie.values
# Gaussian conditional imputation from new.py
cc=['wish','views','team','size','langs','lp_tier','controller','year','budget','free'];z=raw[cc].values.copy();var=np.zeros((len(z),len(cc),len(cc)))
for k in (0,1):
 idx=np.flatnonzero(g==k); zz=z[idx].copy(); mu=np.nanmean(zz,0); cov=pd.DataFrame(zz).cov().fillna(0).values; mask=np.eye(len(cc),dtype=bool)
 for i,j in [(0,1),(2,8),(5,9)]:mask[i,j]=mask[j,i]=True
 cov=np.where(mask,cov,0);cov+=np.eye(len(cc))*1e-8
 miss=np.isnan(zz)
 for pat in np.unique(miss,axis=0):
  m=np.flatnonzero(pat);o=np.flatnonzero(~pat); ii=idx[np.all(miss==pat,axis=1)]
  if not len(m):continue
  reg=cov[np.ix_(m,o)]@np.linalg.pinv(cov[np.ix_(o,o)]);z[np.ix_(ii,m)]=mu[m]+(z[np.ix_(ii,o)]-mu[o])@reg.T
  var[np.ix_(ii,m,m)]=cov[np.ix_(m,m)]-reg@cov[np.ix_(o,m)]
df=pd.DataFrame(z,columns=cc);df['indie']=g;df['multi']=raw.multi;df['early']=raw.early;df=pd.concat([df,cat],axis=1)
# model78.py feature construction, Sobol multiple imputation
N=len(raw); S=32; q=qmc.Sobol(d=8,scramble=True,seed=178).random_base2(5).clip(.00001,.99999)
core=['wish','views','team','size','lp_tier','free','controller']; M=np.tile(df[core].values[:,None,:],(1,S,1));missing=raw[core].isna().any(axis=1).values; masks=raw[core].isna().values
for i in np.flatnonzero(missing):
 mask=masks[i]
 if mask[:2].any():
  u,v=np.linalg.eigh(var[i,:2,:2]);M[i,:,:2]+=ndtri(q[:,:2])@(v@np.diag(np.sqrt(u.clip(0)))).T
 for j in [2,3]:
  if mask[j]: M[i,:,j]+=np.sqrt(max(0,var[i,j,j]))*ndtri(q[:,j])
 if mask[4]:
  vs=np.sort(raw.loc[(g==g[i])&raw.price_tier.notna(),'price_tier'].values);z=vs[(q[:,4]*len(vs)).astype(int)];M[i,:,4]=np.log1p(z);M[i,:,5]=(z==0)
 if mask[6]: M[i,:,6]=(q[:,5]<raw.controller[g==g[i]].mean())
for gg in [0,1]:
 known=(g==gg)&~masks[:,0]&~masks[:,1]; v=raw.loc[known,['wish','views']].values
 for j in [0,1]:
  k=1-j; obs=v[:,k];dep=v[:,j];co=np.polyfit(obs,dep,1);res=dep-np.polyval(co,obs);o=np.argsort(res);res=res[o];obs=obs[o]
  for i in np.flatnonzero((g==gg)&masks[:,j]&~masks[:,k]):
   x0=M[i,0,k];w=np.exp(-.5*((obs-x0)/(.9*np.std(obs)))**2);w=.3*w/w.sum()+.7/len(w);M[i,:,j]=np.polyval(co,x0)+np.interp(q[:,j],np.cumsum(w),res)
 for j in [2,3]:
  val=np.sort(raw.loc[(g==gg)&~masks[:,j],core[j]].values)
  for i in np.flatnonzero((g==gg)&masks[:,j]):
   if j==2 and pd.notna(raw.budget.iloc[i]):
    z=raw.loc[(g==gg)&~masks[:,j]&raw.budget.notna(),[core[j],'budget']].values;w=np.exp(-.5*((z[:,1]-raw.budget.iloc[i])/.5)**2);o=np.argsort(z[:,0]);w=w[o];M[i,:,j]=np.interp(q[:,j],np.cumsum(w)/w.sum(),z[o,0]);
   else: M[i,:,j]=val[(q[:,j]*len(val)).astype(int)]
genres=sorted(set(raw.genre)-{'missing'}); G=np.array([genres.index(v) if v in genres else -1 for v in raw.genre]); gm=G<0;missing|=gm;G=np.tile(G[:,None],(1,S));
for i in np.flatnonzero(gm):
 ix=(raw.age==raw.age.iloc[i])&(raw.multi==raw.multi.iloc[i])&(~gm);cnt=np.array([(raw.genre[ix]==v).sum() for v in genres])+2.;G[i]=np.searchsorted(np.cumsum(cnt/cnt.sum()),q[:,6])
cols=[];arr=[];pens=[]
def add(k,z,pen):
 if z.ndim==1:z=np.broadcast_to(z[:,None],(N,S))
 z=z.astype('float64'); z=(z-z[:n].mean())/max(z[:n].std(),1e-8); cols.append(k);arr.append(z);pens.append(pen)
for j,k in enumerate(core):add(k,np.logaddexp(0,M[:,:,j]) if j in [0,1,2,3] else M[:,:,j],2 if k in ['wish','views','lp_tier','free','controller'] else 18)
for k in ['indie','multi','early']:add(k,df[k].values,2)
for j,k in enumerate(genres):add('genre_'+k,(G==j),18)
arr.append(np.ones((N,S)));cols.append('intercept');pens.append(.01);base_len=len(arr)
for j,k in [(0,'wish'),(1,'views'),(4,'lp_tier')]:
 for quant in [.2,.5,.8]:
  t=np.quantile(M[:n,:,j],quant);add(k+'hinge'+str(quant),np.logaddexp(0,2*(M[:,:,j]-t))/2,100)
for j,k in [(0,'wish'),(1,'views'),(4,'lp_tier'),(5,'free')]:add(k+'_indie',(M[:,:,j]-M[:n,:,j].mean())*g[:,None],100)
add('wish_views',(M[:,:,0]-M[:n,:,0].mean())*(M[:,:,1]-M[:n,:,1].mean()),150)
for k in ['year','langs','budget']:add(k,df[k].values,150)
Z=np.stack(arr,axis=-1); Z0=Z[:,0,:];pen=np.array(pens);folds=[]
for seed in [107,3487,881]:folds.extend(list(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y)))
def fit(a,k,shrink=1):
 p=pen[:k].copy();p[base_len:]*=shrink; ai=a[~missing[a]];bi=a[missing[a]];A=Z0[ai,:k].copy();Bf=Z[bi,:,:k].copy().reshape(-1,k);sign=2*y[ai]-1;sb=2*y[bi]-1
 def fun(w):
  t=(A@w)*sign; loss=-log_ndtr(t); g1=-sign*np.exp(-.5*t*t-.5*np.log(2*np.pi)-log_ndtr(t));u=(Bf@w).reshape(-1,S)*sb[:,None];pr=ndtr(u).mean(1).clip(1e-14,1);g2=-sb[:,None]*np.exp(-.5*u*u-.5*np.log(2*np.pi))/pr[:,None]/S;return loss.sum()-np.log(pr).sum()+.5*np.sum(p*w*w),A.T@g1+Bf.T@g2.ravel()+p*w
 return minimize(fun,np.zeros(k),jac=True,method='L-BFGS-B',options={'maxiter':120,'ftol':1e-9}).x
def pred(w,b):
 k=len(w);z=ndtr(Z0[b,:k]@w);mi=missing[b];z[mi]=ndtr(Z[b[mi],:,:k]@w).mean(1);return z
# Three-component Gaussian mixture from experiment83/84.
orig=raw[['wish','views']].values;maskmarket=masks[:,:2].any(1);Mref=M.copy();Zref=Z.copy();k=len(cols)-3

def remap(M):
 zz=Zref.copy()
 def change(name,z0,z):
  zz[maskmarket,:,cols.index(name)]=(z[maskmarket]-z0[:n].mean())/max(z0[:n].std(),1e-8)
 for j,key in [(0,'wish'),(1,'views')]:
  change(key,np.logaddexp(0,Mref[:,:,j]),np.logaddexp(0,M[:,:,j]))
  for quant in [.2,.5,.8]:
   t=np.quantile(Mref[:n,:,j],quant);change(key+'hinge'+str(quant),np.logaddexp(0,2*(Mref[:,:,j]-t))/2,np.logaddexp(0,2*(M[:,:,j]-t))/2)
  t=Mref[:n,:,j].mean();change(key+'_indie',(Mref[:,:,j]-t)*g[:,None],(M[:,:,j]-t)*g[:,None])
 a,b=Mref[:n,:,:2].mean(axis=(0,1));change('wish_views',(Mref[:,:,0]-a)*(Mref[:,:,1]-b),(M[:,:,0]-a)*(M[:,:,1]-b));return zz
mm=Mref.copy()
for gg in [0,1]:
 v=orig[(g==gg)&~maskmarket];gmix=GaussianMixture(n_components=3,covariance_type='full',reg_covar=.005,random_state=177,n_init=3).fit(v)
 for i in np.flatnonzero((g==gg)&maskmarket):
  mis=np.flatnonzero(masks[i,:2]);obs=np.flatnonzero(~masks[i,:2]);means=gmix.means_;covs=gmix.covariances_;w=gmix.weights_.copy()
  if len(obs):
   j=mis[0];o=obs[0];x0=orig[i,o];w*=norm.pdf(x0,means[:,o],np.sqrt(covs[:,o,o]));w/=w.sum();mu=means[:,j]+covs[:,j,o]/covs[:,o,o]*(x0-means[:,o]);sd=np.sqrt(covs[:,j,j]-covs[:,j,o]**2/covs[:,o,o]);xx=np.linspace(np.min(mu-7*sd),np.max(mu+7*sd),600);cdf=(ndtr((xx[:,None]-mu)/sd)*w).sum(1);mm[i,:,j]=np.interp(q[:,j],cdf,xx)
  else:
   c=np.searchsorted(np.cumsum(w),q[:,7]);mm[i,:,:2]=np.array([means[h]+np.linalg.cholesky(covs[h])@ndtri(q[t,:2]) for t,h in enumerate(c)])
Zbase=remap(mm); p0=pen.copy();test=np.arange(n,N)
# Train the reference and the selected V86 variant. Same fold seeds and penalties.
res={}
for name in ['mixture3','group_interactions']:
 Z=Zbase.copy()[:,:,:k];pen=p0.copy()[:k];extra=[];ep=[]
 def addz(z,p):
  z=np.broadcast_to(z,(N,S));z=(z-z[:n].mean())/max(z[:n].std(),1e-8);extra.append(z);ep.append(p)
 if name=='group_interactions':
  for c in ['team','size','multi','early','controller']:
   addz(Z[:,:,cols.index(c)]*(g[:,None]-.5),150)
  for c in ['wish','views','lp_tier']:
   for cc in ['early','multi']:
    addz(Z[:,:,cols.index(c)]*Z[:,:,cols.index(cc)],250)
 if extra:Z=np.concatenate([Z,np.stack(extra,-1)],axis=-1);pen=np.r_[pen,ep]
 Z0=Z[:,0,:];oo=np.zeros((3,n));pp=[];kk=Z.shape[-1]
 for j,(a,b) in enumerate(folds):
  w=fit(a,kk,1);oo[j//5,b]=pred(w,b);pp.append(pred(w,test))
 res[name+'__o']=oo;res[name+'__p']=np.array(pp).reshape(3,5,-1).mean(1)
 print(name,'AUC',np.round([roc_auc_score(y,o) for o in oo],7),'LL',np.mean([log_loss(y,o) for o in oo]),flush=True)
# Final selected transformation from select86.py; no validation proxies needed at inference.
sub = pd.read_csv(args.base, dtype={"id": str})
if (list(sub) != ["id", "target"] or not te.id.is_unique or te.id.isna().any()
        or not sub.id.equals(te.id) or not sub.target.between(0, 1).all()):
    raise ValueError("V85 must contain valid id,target predictions in test.csv order.")
p=lambda x:ndtri(x.clip(1e-10,1-1e-10));s=p(sub.target.values)
ref=p(np.c_[res['mixture3__o'],res['mixture3__p']]);z=p(np.c_[res['group_interactions__o'],res['group_interactions__p']]);delta=[]
for j in range(3):
 a,b=ref[j],z[j];good=~missing[:n];slope=np.cov(a[:n][good],b[:n][good])[0,1]/np.var(b[:n][good]);d=b*slope-a;d-=d[:n][good].mean();d[n:]*=s.std()/a[n:].std();delta.append(d[n:])
z = np.mean(delta, axis=0) * masks[n:, 1]
mask = np.abs(z) > 1e-12
out = sub.copy()
out.loc[mask, "target"] = ndtr(s[mask] + z[mask])
if len(out) != 1600 or not out.id.equals(te.id) or not out.target.between(0, 1).all():
    raise ValueError("V86 predictions must cover all 1600 test IDs and be within [0, 1].")

args.output.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(args.output, index=False)
print(f"Predictions changed from V85: {mask.sum()}")
print(f"Wrote {len(out)} predictions to {args.output}")
