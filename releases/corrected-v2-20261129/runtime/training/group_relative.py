"""Outcome-only group advantages, with no value predictions or time discount."""
import math

def group_advantages(scores,epsilon=1e-6):
 if len(scores)<2 or not all(math.isfinite(x) for x in scores):
  raise ValueError('A finite group of at least two outcomes is required')
 mean=sum(scores)/len(scores)
 std=math.sqrt(sum((x-mean)**2 for x in scores)/len(scores))
 return [(x-mean)/max(std,epsilon) for x in scores],dict(mean=mean,std=std,zero_variance=std<epsilon)
