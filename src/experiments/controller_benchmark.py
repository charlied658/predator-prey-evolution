"""Common first-life benchmark: priorities, neural policies, trees and manual rules.

Adapted controller representations in one current sandbox, not a retrospective
reproduction of historical engines. No co-evolution: fixed opponents isolate
each role's learning. Run with -u for progress.
"""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.paths import ROOT
from src.simulation.hunger_tree import (DEFAULTS,BASELINE,PREDATOR_BASELINE,FEATURES,
    PREDATOR_FEATURES,episode,action,random_tree,mutate)
from src.simulation.vision_pilot import setup,seed_mean_interval
from src.experiments.hunger_coevolution import predator_score
from src.experiments.hunger_tree_pilot import save_replay

METHODS=('parameters','neural-actions','neural-movement','tree')


def actions(role):
    result=[]
    for kind in ('approach','away'):
        for obj in (('prey',) if role=='predator' else ('food','predator')):
            for order in ('distance','route_distance'):
                for rank in (range(1) if role=='predator' else range(3)):
                    result.append(action(kind,object=obj,rank=rank,order=order))
    result += [action('location',selector=s) for s in ('unvisited','oldest','random')]+[action('stay')]
    if role=='predator':result.append(action('continue'))
    return result


def features(role):return PREDATOR_FEATURES if role=='predator' else FEATURES


def input_count(role):return len(features(role))+(3 if role=='predator' else 6)


def observation_vector(obs,role):
    result=[np.clip(2*(obs['features'][key]-lo)/(hi-lo)-1,-1,1)
            for key,(lo,hi) in features(role).items()]
    # Actions receive visible object geometry through their supplied primitives.
    # Motor networks must also receive direction, not distance alone.
    for kind in (('prey',) if role=='predator' else ('food','predator')):
        visible=[o for o in obs['objects'] if o['type']==kind]
        if visible:
            nearest=min(visible,key=lambda o:o['distance'])
            direction=np.array(nearest['relative_position'],float)
            result.extend((direction/max(np.linalg.norm(direction),1e-12)).tolist()+[1.])
        else:result.extend([0.,0.,0.])
    return np.array(result)


def gene_count(method,role):
    if method=='parameters':return 4
    outputs=2 if method=='neural-movement' else len(actions(role))
    return (input_count(role)+1)*8+9*outputs


def policy(genome,method,role):
    if method=='tree':return genome
    genes=np.array(genome,float)
    if method=='parameters':
        # Fixed broad priorities; genes tune threat distance and target choices.
        def parameter_policy(obs):
            f=obs['features'];distance=48*genes[0]
            order='route_distance' if genes[1]>.5 else 'distance'
            selector=('unvisited','oldest','random')[min(2,int(genes[2]*3))]
            if role=='prey':
                if f['predator_visible'] and f['predator_distance']<distance:return action('away',object='predator',rank=0,order=order)
                if f['food_count']:
                    return action('approach',object='food',rank=min(2,int(genes[3]*3)),order=order)
                return action('location',selector=selector)
            if f['prey_visible']:return action('approach',object='prey',rank=0,order=order)
            if genes[3]>.5 and f['target_distance']>2.4 and f['target_age']<distance:return action('continue')
            return action('location',selector=selector)
        return parameter_policy
    n=input_count(role);cut=(n+1)*8
    incoming=genes[:cut].reshape(n+1,8);outgoing=genes[cut:].reshape(9,-1)
    choices=actions(role)
    def neural(obs):
        hidden=np.tanh(np.r_[observation_vector(obs,role),1.]@incoming)
        output=np.r_[hidden,1.]@outgoing
        if method=='neural-movement':
            command=np.tanh(output);return action('move',dx=float(command[0]),dy=float(command[1]))
        return choices[int(np.argmax(output))]
    return neural


def initialize(method,role,rng,size):
    if method=='tree':return [random_tree(rng,3,role) for _ in range(size)]
    if method=='parameters':return [rng.uniform(0,1,4).tolist() for _ in range(size)]
    return [rng.normal(0,.5,gene_count(method,role)).tolist() for _ in range(size)]


def offspring(population,scores,rng,method,role):
    order=np.lexsort((rng.random(len(scores)),-np.asarray(scores)))
    children=[deepcopy(population[i]) for i in order[:2]]
    while len(children)<len(population):
        contestants=rng.choice(len(population),3,replace=False)
        parent=population[int(contestants[np.argmax(np.asarray(scores)[contestants])])]
        if method=='tree':child=mutate(parent,rng,3,role)
        else:
            child=np.array(parent,float);count=max(1,round(.1*len(child)))
            indices=rng.choice(len(child),count,replace=False)
            child[indices]+=rng.normal(0,.15 if method=='parameters' else .2,count)
            child=np.clip(child,0,1) if method=='parameters' else np.clip(child,-5,5)
            child=child.tolist()
        children.append(child)
    return deepcopy(population[int(order[0])]),children


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/controller-benchmark')
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--generations',type=int,default=6)
    p.add_argument('--population',type=int,default=8);p.add_argument('--training-starts',type=int,default=4)
    p.add_argument('--test-starts',type=int,default=16);p.add_argument('--eval-every',type=int,default=3)
    p.add_argument('--roles',nargs='+',choices=('prey','predator'),default=['prey','predator'])
    args=p.parse_args()
    if min(args.seeds,args.generations,args.training_starts,args.test_starts,args.eval_every)<=0 or args.population<4:p.error('Positive budgets and population >=4 required')
    out=args.output;out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    config=dict(DEFAULTS);terrain=dict(resolution=96,solid=[0]*96**2,preset='Empty arena');world=setup(terrain)
    (out/'terrain.json').write_text(json.dumps(terrain))
    design=dict(budget=vars(args)|{'output':str(out)},config=config,methods=list(METHODS),
        scope='Freshly trained adapted representations in common current sandbox; not historical-engine reproductions.',
        fairness='Same sampled training starts, held-out starts, population, generations, fitness, sensing feature summaries and decision frequency. Same selection; representation-specific mutation. No baseline seeding.',
        assistance='Parameters, neural-actions, trees and manual use programmed navigation and action primitives. Neural-movement outputs velocities with collision handling and no goal navigation.',
        parameter_encoding='Four bounded genes: threat distance, straight/path distance ordering, exploration selector, food rank (prey) or target persistence (predator). Fixed priority structure; not physical-trait evolution.',
        neural_encoding='Eight tanh hidden units; feature summaries normalized by declared ranges plus unit direction and presence of nearest visible food/opponent. Action network chooses all legal action variants; movement network chooses two velocity components. This differs from historical neural inputs.',
        mutation='Same tournament-of-three and two elites. Trees: one node mutation; vectors: random 10% of coordinates (at least one), Gaussian steps. Scales are declared defaults, not optimized for each method.',
        opponents='Prey faces fixed manual predator. Predator faces fixed food-only prey. No co-evolution.',
        fitness={'prey':'survival seconds','predator':'capture*(2-capture_time/30); starvation is zero'},
        tests='Same 16 (or configured count) held-out scenarios per role and all seeds/methods, never used for selection; CIs across optimizer seeds conditional on test suite.',
        initialization='Entirely random; generation 0 is training-selected winner. Manual rules evaluated separately, not inserted into populations.',
        eval_seed_base=780000000,training_seed_base=770000000,
        gene_counts={role:{method:gene_count(method,role) if method!='tree' else 'Variable; depth <=3' for method in METHODS} for role in args.roles})
    (out/'design.json').write_text(json.dumps(design,indent=2))
    tests=np.arange(args.test_starts)+780000000;rows=[];train=[];models={};replays={};episodes=0
    def play(controller,role,scenario,trace=None):
        nonlocal episodes
        episodes+=1
        return episode(controller if role=='prey' else BASELINE['no'],int(scenario),world,config,trace,
                       predator_tree=PREDATOR_BASELINE if role=='prey' else controller)
    def score(result,role):return result['survival'] if role=='prey' else predator_score(result,config['seconds'])
    def check(controller,role,method,seed,generation,elapsed,budget):
        for scenario in tests:
            r=play(controller,role,scenario)
            rows.append(dict(role=role,method=method,seed=seed,generation=generation,scenario=int(scenario),score=score(r,role),capture=float(r['death']=='captured'),capped_capture_time=r['survival'] if r['death']=='captured' else config['seconds'],train_seconds=elapsed,training_evaluations=budget,**r))
        with (out/'measurements.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for role in args.roles:
        manual=BASELINE if role=='prey' else PREDATOR_BASELINE
        check(manual,role,'manual',-1,-1,0,0)
        reference=[r for r in rows if r['role']==role and r['method']=='manual']
        trace=[];result=play(manual,role,tests[0],trace)
        replays[f'{role}/manual']=dict(frames=trace,result=result)
        print(f'Manual {role} | score {np.mean([r["score"] for r in reference]):.3f}',flush=True)
        for seed in range(args.seeds):
            for method in METHODS:
                rng=np.random.default_rng(91000+seed)
                population=initialize(method,role,rng,args.population);elapsed=0.;budget=0
                models[f'{role}/{method}/{seed}']={}
                for generation in range(args.generations+1):
                    ids=np.arange(args.training_starts)+770000000+generation*100
                    tick=time.perf_counter()
                    results=[[play(policy(g,method,role),role,i) for i in ids] for g in population]
                    scores=[np.mean([score(r,role) for r in rs]) for rs in results]
                    champion,children=offspring(population,scores,rng,method,role)
                    elapsed+=time.perf_counter()-tick;budget+=args.population*len(ids)
                    train.append(dict(role=role,method=method,seed=seed,generation=generation,best_score=max(scores),zero_fraction=float(np.mean(np.array(scores)==0)),train_seconds=elapsed,training_evaluations=budget))
                    if generation%args.eval_every==0 or generation==args.generations:
                        check(policy(champion,method,role),role,method,seed,generation,elapsed,budget)
                        models[f'{role}/{method}/{seed}'][str(generation)]=champion
                        (out/'models.json').write_text(json.dumps(models))
                    print(f'{role} | {method} | seed {seed+1}/{args.seeds} | generation {generation}/{args.generations} | train {max(scores):.3f} | elapsed {time.perf_counter()-started:.1f}s',flush=True)
                    population=children
                if seed==0:
                    for g in (0,args.generations):
                        trace=[];controller=policy(models[f'{role}/{method}/{seed}'][str(g)],method,role)
                        result=play(controller,role,tests[0],trace)
                        replays[f'{role}/{method}/{g}']=dict(frames=trace,result=result)
    with (out/'training.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(train[0]));w.writeheader();w.writerows(train)
    (out/'replays.json').write_text(json.dumps(replays))
    fig,axes=plt.subplots(len(args.roles),3,figsize=(15,4.5*len(args.roles)),squeeze=False,layout='constrained')
    summary={};colors=dict(zip(METHODS,['#8e6ca8','#3783ad','#dd9b36','#149c94']))
    for row,role in enumerate(args.roles):
        summary[role]={};metrics=('score','food','capture') if role=='prey' else ('score','capture','capped_capture_time')
        for ax,metric in zip(axes[row],metrics):
            manual=np.mean([r[metric] for r in rows if r['role']==role and r['method']=='manual'])
            ax.axhline(manual,color='#444',ls='--',label='Manual rules')
            for method in METHODS:
                gs=sorted({r['generation'] for r in rows if r['role']==role and r['method']==method})
                values=np.array([[np.mean([r[metric] for r in rows if r['role']==role and r['method']==method and r['seed']==s and r['generation']==g]) for g in gs] for s in range(args.seeds)])
                mean,lo,hi=seed_mean_interval(values);ax.plot(gs,mean,marker='o',label=method,color=colors[method]);ax.fill_between(gs,lo,hi,color=colors[method],alpha=.12)
                if metric=='score':
                    m,l,h=seed_mean_interval((values[:,-1]-values[:,0])[:,None])
                    endpoint=[r for r in rows if r['role']==role and r['method']==method and r['generation']==args.generations]
                    gap=values[:,-1]-manual;gm,gl,gh=seed_mean_interval(gap[:,None])
                    summary[role][method]=dict(initial=float(mean[0]),final=float(mean[-1]),gain=float(m[0]),gain_ci95=[float(l[0]),float(h[0])],manual=float(manual),final_seed_scores=values[:,-1].tolist(),final_minus_manual=dict(mean=float(gm[0]),ci95=[float(gl[0]),float(gh[0])]),final_metrics={k:float(np.mean([r[k] for r in endpoint])) for k in ('survival','food','capture','capped_capture_time','train_seconds','training_evaluations')})
            ax.set(title=f'{role}: {metric}',xlabel='Generation');ax.legend(fontsize=8)
        # Paired endpoint differences, no claim of superiority from overlapping curves alone.
        tree=np.array(summary[role]['tree']['final_seed_scores'])
        summary[role]['tree_minus_others']={}
        for method in METHODS[:-1]:
            m,l,h=seed_mean_interval((tree-summary[role][method]['final_seed_scores'])[:,None])
            summary[role]['tree_minus_others'][method]=dict(mean=float(m[0]),ci95=[float(l[0]),float(h[0])])
    fig.suptitle('Shared sandbox | fixed opponents | mean and pointwise 95% intervals across training seeds')
    fig.savefig(out/'outcomes.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(len(args.roles),2,figsize=(12,4.2*len(args.roles)),squeeze=False,layout='constrained')
    for row,role in enumerate(args.roles):
        for ax,xkey in zip(axes[row],('training_evaluations','train_seconds')):
            baseline=np.mean([r['score'] for r in rows if r['role']==role and r['method']=='manual'])
            ax.axhline(baseline,color='#444',ls='--',label='Manual rules')
            for method in METHODS:
                gs=sorted({r['generation'] for r in rows if r['role']==role and r['method']==method})
                ys=np.array([[np.mean([r['score'] for r in rows if r['role']==role and r['method']==method and r['seed']==s and r['generation']==g]) for g in gs] for s in range(args.seeds)])
                xs=[np.mean([r[xkey] for r in rows if r['role']==role and r['method']==method and r['generation']==g]) for g in gs]
                mean,lo,hi=seed_mean_interval(ys);ax.plot(xs,mean,label=method,color=colors[method]);ax.fill_between(xs,lo,hi,color=colors[method],alpha=.12)
            ax.set(title=role,xlabel=xkey.replace('_',' '),ylabel='Held-out fitness');ax.legend(fontsize=8)
    fig.suptitle('Learning efficiency | elapsed time excludes held-out tests and plot generation')
    fig.savefig(out/'efficiency.png',dpi=160);plt.close(fig)
    save_replay(out,terrain,{key:dict(tree=key+'\nSaved policy; see models.json and design.json for encoding.',frames=value['frames']) for key,value in replays.items()},config)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    design.update(episodes_simulated=episodes,wall_seconds=time.perf_counter()-started,completed=True)
    (out/'design.json').write_text(json.dumps(design,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
