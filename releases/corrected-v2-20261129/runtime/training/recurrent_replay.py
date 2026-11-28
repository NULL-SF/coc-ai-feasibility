"""Ragged recurrent PPO replay across independent episodes; 16-step TBPTT."""
import torch

def recurrent_windows(head,trajectories,window_size=16):
    if not trajectories:return
    hidden=head.initial_memory(len(trajectories))
    maximum=max(len(t[0]) for t in trajectories)
    for start in range(0,maximum,window_size):
        lengths=[min(window_size,max(0,len(t[0])-start)) for t in trajectories]
        offsets=[];observations=[]
        for (steps,_,_),length in zip(trajectories,lengths):
            offsets.append(len(observations));observations.extend(s['observation'] for s in steps[start:start+length])
        operation_groups=None
        if head.backbone.typed_encoder is not None and not head.draft:
            fused,maps,operation_tokens=head.backbone.forward_combat_batch(observations)
            operation_groups=operation_tokens.split([len(o['resources']) for o in observations])
        else:fused,maps=head.backbone.forward_batch(observations)
        records=[];logps=[];values=[];entropies=[]
        for tick in range(max(lengths)):
            active=[i for i,n in enumerate(lengths) if tick<n]
            owners=head._tensor(active,torch.long)
            indices=head._tensor([offsets[i]+tick for i in active],torch.long)
            steps=[trajectories[i][0][start+tick] for i in active]
            current,state=head.memory_step(fused[indices],hidden[owners])
            lp,value,entropy=head.evaluate_encoded_batch([s['observation'] for s in steps],[s['action'] for s in steps],current,maps[indices],skip_nonspatial=True,action_items=torch.cat([operation_groups[offsets[i]+tick] for i in active]) if operation_groups is not None else None)
            hidden=hidden.index_copy(0,owners,state)
            records.extend((s,trajectories[i][1][start+tick],trajectories[i][2][start+tick]) for i,s in zip(active,steps))
            logps.append(lp);values.append(value);entropies.append(entropy)
        yield records,torch.cat(logps),torch.cat(values),torch.cat(entropies)
        # The learner backpropagates before requesting the next window.
        hidden=hidden.detach()
