"""Small, inspectable NumPy PPO actor-critic for a one-dimensional continuous action.

Fixed Gaussian exploration in latent space; tanh maps samples to bounded actions.
The importance ratio is computed in latent space (the fixed invertible transform
cancels in the ratio). Separate two-layer tanh actor and critic, Adam, GAE and
clipped surrogate. No external deep-learning framework required.
"""
import numpy as np
import pandas as pd
from .environment import DispatchEnv, run_policy, summarize

class MLP:
    def __init__(self, n, rng, width=32):
        self.params = [
            rng.normal(0, np.sqrt(1/n), (n, width)), np.zeros(width),
            rng.normal(0, np.sqrt(1/width), (width,width)), np.zeros(width),
            rng.normal(0, .03, (width,1)), np.zeros(1)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        w,b,u,c,q,r = self.params
        h = np.tanh(x@w+b)
        g = np.tanh(h@u+c)
        return (g@q+r).ravel(), (x,h,g)

    def predict(self,x):
        return self.forward(np.atleast_2d(x))[0]

    def update(self, cache, delta, lr):
        x,h,g = cache
        w,b,u,c,q,r = self.params
        dz = np.asarray(delta).reshape(-1,1)
        dg = (dz@q.T)*(1-g*g)
        dh = (dg@u.T)*(1-h*h)
        grads = [x.T@dh, dh.sum(axis=0), h.T@dg,dg.sum(axis=0),g.T@dz,dz.sum(axis=0)]
        norm = np.sqrt(sum((a*a).sum() for a in grads))
        self.t += 1
        for i, grad in enumerate(grads):
            grad = grad/max(1.,norm/.5)
            self.m[i] = .9*self.m[i]+.1*grad
            self.v[i] = .999*self.v[i]+.001*grad**2
            self.params[i] -= lr*(self.m[i]/(1-.9**self.t))/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)

class PPO:
    def __init__(self, seed=42, std=.55):
        self.rng = np.random.default_rng(seed)
        self.actor = MLP(12,self.rng)
        self.critic = MLP(12,self.rng)
        self.std = std

    def action(self, obs):
        return float(np.tanh(self.actor.predict(obs)[0]))

    def log_prob(self, z, mean):
        return -.5*((z-mean)/self.std)**2 - np.log(self.std*np.sqrt(2*np.pi))

    def rollout(self, frame):
        env = DispatchEnv(frame)
        obs = env.reset()
        xs,zs,rs,vs,lps = [],[],[],[],[]
        done = False
        while not done:
            mean = self.actor.predict(obs)[0]
            z = self.rng.normal(mean,self.std)
            xs.append(obs); zs.append(z); vs.append(self.critic.predict(obs)[0])
            lps.append(self.log_prob(z,mean))
            obs,r,done,_ = env.step(np.tanh(z)); rs.append(r)
        v = np.array(vs); r = np.array(rs)
        adv = np.zeros_like(r); last=0.
        for i in reversed(range(len(r))):
            next_v = v[i+1] if i+1<len(r) else 0.
            last = r[i]+.99*next_v-v[i]+.99*.95*last
            adv[i] = last
        return np.array(xs), np.array(zs), np.array(lps), adv, adv+v, float(r.sum())

    def train(self, train, validation, episodes=150, length=168):
        history=[]; best=None; best_score=np.inf
        if len(train)<length:
            raise ValueError("Training segment shorter than an episode.")
        for ep in range(1, episodes+1):
            start = self.rng.integers(0,len(train)-length+1)
            x,z,old,adv,ret,reward = self.rollout(train.iloc[start:start+length])
            adv = (adv-adv.mean())/(adv.std()+1e-8)
            losses=[]
            for _ in range(8):
                for idx in np.array_split(self.rng.permutation(len(x)), 3):
                    m, ac = self.actor.forward(x[idx])
                    ratio = np.exp(np.clip(self.log_prob(z[idx],m)-old[idx],-15,15))
                    a = adv[idx]
                    unclipped = ratio*a
                    clipped = np.clip(ratio,.8,1.2)*a
                    losses.append(-np.mean(np.minimum(unclipped,clipped)))
                    active = ~(((a>0)&(ratio>1.2))|((a<0)&(ratio<.8)))
                    grad = -active.astype(float)*a*ratio*(z[idx]-m)/self.std**2/len(idx)
                    self.actor.update(ac,grad,3e-4)
                    value, vc = self.critic.forward(x[idx])
                    self.critic.update(vc,2*(value-ret[idx])/len(idx),1e-3)
            row=dict(episode=ep, environment_steps=ep*length, training_reward=reward,
                     actor_loss=float(np.mean(losses)), validation_score=np.nan)
            if ep==1 or ep%10==0 or ep==episodes:
                trace = run_policy(validation,lambda env:self.action(env.observation()))
                kpi=summarize(trace)
                score=kpi["total_cost_inr"]+100*(kpi["demand_kwh"]-kpi["served_kwh"])+8*200*max(0,.5-kpi["final_soc"])
                row["validation_score"]=score
                if score<best_score:
                    best_score=score
                    best=[p.copy() for p in self.actor.params]
            history.append(row)
        self.actor.params=best
        return pd.DataFrame(history)

    def save(self,path):
        np.savez_compressed(path, **{f"p{i}":p for i,p in enumerate(self.actor.params)})

    @classmethod
    def load(cls,path):
        model=cls()
        with np.load(path,allow_pickle=False) as f:
            model.actor.params=[f[f"p{i}"] for i in range(6)]
        return model
