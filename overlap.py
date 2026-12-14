import sys
from pathlib import Path
p=Path(sys.argv[1])
sys.path[:0]=[str(p/'src'),str(p/'scripts')]
from run_research import *
f=restrict_sample(validate_data(pd.read_csv(p/'data/factors.csv')),'2004-01-01','2017-12-31')
x,m,s=standardize(f,FACTOR_COLUMNS)
g,t=[fit_hmm(x,n_states=3,family=family,nu=5,n_init=6,max_iter=120,random_state=seed) for family,seed in [('gaussian',72),('student_t',172)]]
rows=agreement_rows('monolithic_3state',g,t,m,s)
hits=[]
for row in rows:
 order=list(map(int,row['candidate_order'].split('|')))
 h=g.smoothed.argmax(1)==t.smoothed[:,order].argmax(1)
 hits.append(h)
 print(row,h.sum())
a,b,c,d=hits
assert len(f)==168 and (a==d).all() and (a.sum(),b.sum(),c.sum())==(100,65,61)
print('Both, mean only, Bhattacharyya only, neither:',(a&c).sum(),(a&~c).sum(),(~a&c).sum(),(~a&~c).sum())
assert (a & c).sum()==0 and (a ^ c).sum()==161
