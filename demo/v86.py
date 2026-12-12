"""Portable V86 inference. Applies V85 and V86 corrections over an estimated V83 base."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri

@lru_cache(maxsize=1)
def assets():
    with np.load(Path(__file__).with_name('v86.npz'), allow_pickle=False) as archive:
        return dict(archive)

def impute_market(market,group,d):
    q=d['q']
    values=np.broadcast_to(market[:,None,:],(len(group),len(q),2)).copy()
    for g in (0,1):
        weights,means,covs=[d[key][g] for key in ('mix','means','covs')]
        both=(group==g)&np.isnan(market).all(1)
        if both.any():
            c=np.searchsorted(weights.cumsum(),q[:,7])
            values[both]=means[c]+np.einsum('ijk,ik->ij',np.linalg.cholesky(covs[c]),ndtri(q[:,:2]))
        for j in (0,1):
            o=1-j
            idx=np.where((group==g)&np.isnan(market[:,j])&np.isfinite(market[:,o]))[0]
            for x in np.unique(market[idx,o]):
                var=covs[:,o,o]
                w=weights*np.exp(-.5*(x-means[:,o])**2/var)/np.sqrt(var)
                w/=w.sum()
                mu=means[:,j]+covs[:,j,o]/var*(x-means[:,o])
                sd=np.sqrt(covs[:,j,j]-covs[:,j,o]**2/var)
                grid=np.linspace(min(mu-7*sd),max(mu+7*sd),600)
                cdf=(ndtr((grid[:,None]-mu)/sd)*w).sum(1)
                values[idx[market[idx,o]==x],:,j]=np.interp(q[:,j],cdf,grid)
    return values

def features(rows,d,impute=impute_market):
    # Input order is defined in team_service.score_games. Demand counts are in thousands.
    q=d['q']
    def num(i,lo=0,hi=1):
        x=np.array([r[i] for r in rows],float)
        return np.where((x>=lo)&(x<=hi),x,np.nan)
    g=num(7).astype(int)
    wish,views=num(0,.01,1500),num(1,.01,6000)
    price,team,size=num(2,0,65),num(6,1,420),num(12,.1,250)
    budget=num(14,.00001,np.inf)
    tier=np.select([price==0,price<3.8,price<7.5,price<12.5,price<17.5,price<25,price<35,price<45,price<55],[0,2.99,4.99,9.99,14.99,19.99,29.99,39.99,49.99],default=59.99)
    market=impute(np.log(np.column_stack([wish,views])),g,d)
    def fill(x,key):
        choices=np.stack([d[key+str(i)] for i in (0,1)])
        return np.where(np.isnan(x[:,None]),choices[g],x[:,None])
    tier=fill(np.where(np.isnan(price),np.nan,tier),'price')
    teams=np.log(fill(team,'team'))
    for i in np.flatnonzero(np.isnan(team)&np.isfinite(budget)):
        z=d['conditional'+str(g[i])]
        w=-.5*((z[:,1]-np.log(budget[i]))/.5)**2
        w=np.exp(w-w.max())
        teams[i]=np.interp(q[:,2],np.cumsum(w)/w.sum(),z[:,0])
    def binary(x,k):
        prob=np.stack([d['binary0'],d['binary1']])[g,k]
        return np.where(np.isnan(x[:,None]),q[:,5+k]<prob[:,None],x[:,None])
    multi,early=binary(num(8),1),binary(num(9),2)
    raw=[market[:,:,0],market[:,:,1],teams,np.log(fill(size,'size')),np.log1p(tier),(tier==0)*1.,binary(num(10),0)]
    missing=np.isnan(np.column_stack([wish,views,team,size,price,price,num(10)]))
    fields=[np.logaddexp(0,x) for x in raw[:4]]+raw[4:]+[np.broadcast_to(g[:,None],teams.shape),multi,early]
    genres=list(d['genres'])
    genre=np.repeat(np.array([genres.index(r[3]) if r[3] in genres else -1 for r in rows])[:,None],len(q),axis=1)
    for i in np.flatnonzero(genre[:,0]<0):
        age=rows[i][13]
        idx=list(d['ages']).index(age) if age in d['ages'] else -1
        counts=d['genre_probs'][idx,multi[i].astype(int)]
        genre[i]=(counts.cumsum(1)/counts.sum(1,keepdims=True)<q[:,6,None]).sum(1)
    fields.extend([(genre==j)*1. for j in range(len(genres))])
    for i,j in enumerate([0,1,4]):
        fields.extend(np.logaddexp(0,2*(raw[j]-t))/2 for t in d['thresholds'][:,i])
    centered=[x-c for x,c in zip(raw,d['centers'])]
    fields.extend(centered[j]*g[:,None] for j in [0,1,4,5])
    fields.append(centered[0]*centered[1])
    norm=d['norms'][:len(fields)]
    z=(np.stack(fields,axis=-1)-norm[:,0])/norm[:,1]
    z=np.insert(z,22,1.,axis=2)
    extra=[z[:,:,j]*(g[:,None]-.5) for j in [2,3,8,9,6]]
    extra.extend(z[:,:,j]*z[:,:,k] for j in [0,1,4] for k in [9,8])
    scale=d['scalers']
    return np.concatenate([z,(np.stack(extra,axis=-1)-scale[:,0])/scale[:,1]],axis=-1),missing

def design(z,ref,m,rows):
    u=z.mean(1)
    w,v,team,size,p=u[:,:5].T
    r=ref+1.25
    def column(i,lo,hi):
        a=np.array([row[i] for row in rows],float)
        return np.where((a>=lo)&(a<=hi),a,np.nan)
    year=column(5,2012,2025)
    age=column(13,3,18)
    languages=column(11,1,30)
    budget=column(14,0,30000)
    price=column(2,0,65)
    genre_missing=np.array([row[3] is None for row in rows])
    engine=np.array([row[4] for row in rows])
    engine_flags=np.column_stack([engine==name for name in ('Custom engine','GameMaker','Godot','Other','Unity','Unreal Engine')])
    tier=np.searchsorted([0,3.8,7.5,12.5,17.5,25,35,45,55],price)
    tier[~np.isfinite(price)]=-1
    C=np.column_stack([np.nan_to_num((year-2020)/4),np.nan_to_num(np.log1p(languages)-2.1),
        np.nan_to_num(np.log1p(budget)-6.5),np.isnan(budget),np.isnan(languages),genre_missing,
        np.nan_to_num(np.log1p(price)-2.6),engine_flags,*(age==j for j in [3,7,12,16,18]),
        *(tier==j for j in range(10))])
    A=np.column_stack([u,m,r,r**2,np.clip(r,-3,3)**3,r[:,None]*m])
    B=np.column_stack([np.maximum(r[:,None]-np.arange(-2,2.1,.4),0),ndtr(r),np.tanh(r),u[:,:10]*r[:,None],m*r[:,None]**2,z.std(1)[:,:10]])
    D=np.column_stack([np.maximum(x[:,None]-np.arange(-1.5,2,.5),0) for x in [w,v,team,size,p]])
    W=np.column_stack([u[:,:22],m,C,r])
    F=np.column_stack([A,B,C,D])
    return F,W


@lru_cache(maxsize=1)
def correction_models():
    from catboost import CatBoostRegressor
    return tuple(CatBoostRegressor().load_model(str(Path(__file__).with_name(f'base{depth}.cbm')))
                 for depth in (5, 6, 7))


def impute_copula(market, group, data):
    q = ndtri(data['q'])
    draws = np.broadcast_to(market[:,None,:], (len(group), len(q), 2)).copy()
    for g in (0,1):
        margins = data[f'copula_margins{g}']
        rho = data[f'copula_rho{g}']
        spread = np.sqrt(1-rho*rho)
        p = (np.arange(len(margins))+.5)/len(margins)
        both_missing = (group==g) & np.isnan(market).all(1)
        draws[both_missing] = np.column_stack([
            np.interp(ndtr(q[:,0]), p, margins[:,0]),
            np.interp(ndtr(rho*q[:,0]+spread*q[:,1]), p, margins[:,1]),
        ])
        for j in (0,1):
            o = 1-j
            mask = (group==g) & np.isnan(market[:,j]) & np.isfinite(market[:,o])
            observed = ndtri(np.interp(market[mask,o], margins[:,o], p))
            probability = ndtr(rho*observed[:,None]+spread*q[None,:,j])
            draws[mask,:,j] = np.interp(probability, p, margins[:,j])
    return draws


def normal_scores(features, weights):
    samples = ndtr(features[:,:,:weights.shape[1]]@weights.T)
    means = samples.mean(1).reshape(len(features),3,5).mean(2)
    return ndtri(means.clip(1e-10,1-1e-10))


def correction(reference, alternative, ref_weights, alt_weights, calibration):
    slope, offset, scale = calibration.T
    ref = normal_scores(reference, ref_weights)
    alt = normal_scores(alternative, alt_weights)
    return ((alt*slope-ref-offset)*scale).mean(1)


def predict_known(rows):
    data = assets()
    z, missing = features(rows, data)
    reference = normal_scores(z, data['refw']).mean(1)
    x, tree_features = design(z, reference, missing, rows)
    estimate = reference+x@data['hybrid_coef']+data['hybrid_bias']
    estimate += np.mean([model.predict(tree_features,thread_count=2) for model in correction_models()],axis=0)
    needs_v86 = missing[:,1]
    if needs_v86.any():
        subset = z[needs_v86]
        estimate[needs_v86] += correction(subset, subset, data['refw'], data['groupw'], data['stats'])
    needs_v85 = needs_v86 & ~missing[:,0]
    if needs_v85.any():
        copula, _ = features([row for row, use in zip(rows, needs_v85) if use], data, impute=impute_copula)
        estimate[needs_v85] += .5*correction(z[needs_v85], copula, data['v85_normal'], data['v85_copula'], data['v85_calibration'])
    return ndtr(estimate)


def forecast(games,names):
    rows=[tuple(game.get(name) for name in names) for game in games]
    unique=list(dict.fromkeys(rows))
    known=[r for r in unique if r[7] is not None]
    unknown=[r for r in unique if r[7] is None]
    expanded=known+[r[:7]+(g,)+r[8:] for g in (0,1) for r in unknown]
    predictions=predict_known(expanded)
    values=dict(zip(known,predictions))
    if unknown:
        p=assets()['prior']
        a,b=np.split(predictions[len(known):],2)
        values.update(zip(unknown,a*(1-p)+b*p))
    return np.array([values[r] for r in rows])
