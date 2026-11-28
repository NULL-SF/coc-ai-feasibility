"""Full native integer coordinate coverage without a 655-million-way softmax."""
import torch
from torch import nn
from torch.distributions import Categorical

class NativePositionOffsets(nn.Module):
    """p(dx | state, resource, half-tile) p(dy | state, resource, half-tile, dx)."""
    def __init__(self, map_channels):
        super().__init__()
        self.context_encoder=nn.Sequential(nn.Linear(384+map_channels+2,128),nn.SiLU())
        self.x_head=nn.Linear(128,256)
        self.x_embedding=nn.Embedding(256,16)
        self.y_head=nn.Linear(128+16,256)

    def context(self,joint,maps,cells,shape):
        height,width=shape
        xy=torch.stack(((cells%width+.5)/width,(cells//width+.5)/height),-1).to(maps.dtype)
        sampled=torch.nn.functional.grid_sample(maps,(xy*2-1)[:,None,None,:],mode='bilinear',padding_mode='border',align_corners=False)[:,:,0,0]
        return self.context_encoder(torch.cat((joint,sampled,xy),-1))

    def x(self,context):return Categorical(logits=self.x_head(context),validate_args=False)
    def y(self,context,dx):return Categorical(logits=self.y_head(torch.cat((context,self.x_embedding(dx)),-1)),validate_args=False)

    def replay(self,joint,maps,cells,shape,actions,spatial):
        context=self.context(joint,maps,cells,shape)
        dx=torch.tensor([a.get('offset_x',0) for a in actions],device=maps.device,dtype=torch.long)
        dy=torch.tensor([a.get('offset_y',0) for a in actions],device=maps.device,dtype=torch.long)
        if any(bool(s) and ('offset_x' not in a or 'offset_y' not in a) for a,s in zip(actions,spatial.detach().cpu().tolist())):
            raise ValueError('Native coordinate replay requires both integer offsets')
        x=self.x(context);y=self.y(context,dx)
        return torch.where(spatial,x.log_prob(dx)+y.log_prob(dy),0.),torch.where(spatial,x.entropy()+y.entropy(),0.)
