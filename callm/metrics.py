"""PMO trapezoidal Top-K AUC over first unique evaluations, sampled every 100 calls."""
import heapq,math
def independent_metrics(evaluations,budget=None):
 rows=sorted(evaluations,key=lambda x:int(x['oracle_index']));n=len(rows);budget=n if budget is None else budget
 if not rows:return {f'auc_top{k}':0. for k in [1,10,100]}
 if [int(x['oracle_index']) for x in rows]!=list(range(1,n+1)):raise ValueError('Non-contiguous evaluation indices')
 if len({x['canonical_smiles'] for x in rows})!=n:raise ValueError('Duplicate molecular key')
 scores=[float(x['official_score']) for x in rows]
 if any(not math.isfinite(x) for x in scores) or n>budget:raise ValueError('Invalid scores or budget overflow')
 result={};curves={0:{k:0. for k in [1,10,100]}}
 for k in [1,10,100]:
  heap=[];total=0.;previous=0.;exact=0.;tops=[0.]
  for score in scores:
   if len(heap)<k:heapq.heappush(heap,score);total+=score
   elif score>heap[0]:total+=score-heapq.heapreplace(heap,score)
   value=total/len(heap);exact+=(previous+value)/2;previous=value;tops.append(value)
  nodes=list(range(0,n+1,100))
  if nodes[-1]!=n:nodes.append(n)
  area=sum((b-a)*(tops[a]+tops[b])/2 for a,b in zip(nodes,nodes[1:]))
  # Official finish=True carries the last observed Top-K to the fixed budget.
  area+=(budget-n)*tops[-1]
  result[f'auc_top{k}']=area/budget;result[f'exact_auc_top{k}']=exact/n;result[f'final_top{k}']=tops[-1]
  for at in nodes:curves.setdefault(at,{})[k]=tops[at]
 result['curves']=curves
 return result


def compare_auc(rows,budget):
 return independent_metrics(rows,budget)
