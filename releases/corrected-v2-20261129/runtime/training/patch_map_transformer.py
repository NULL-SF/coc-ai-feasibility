"""Map Transformer with linear patch embedding and linear dense reconstruction."""
import math
import torch
from torch import nn

class PatchMapTransformer(nn.Module):
    def __init__(self,input_channels,channels,depth=2):
        super().__init__();self.patch=5;self.channels=channels
        self.embedding=nn.Linear(input_channels*25,channels)
        self.positions=nn.Parameter(torch.randn(1,channels,10,10)*.02)
        self.layers=nn.TransformerEncoder(nn.TransformerEncoderLayer(channels,8,channels*4,dropout=0.,batch_first=True,norm_first=True),depth,enable_nested_tensor=False)
        self.reconstruct=nn.Linear(channels,channels*25)
        self.local=nn.Linear(input_channels,channels)
        self.norm=nn.LayerNorm(channels)

    def forward(self,x):
        batch,_,height,width=x.shape;ph=math.ceil(height/5);pw=math.ceil(width/5)
        padded=torch.nn.functional.pad(x,(0,pw*5-width,0,ph*5-height))
        tokens=torch.nn.functional.unfold(padded,kernel_size=5,stride=5).transpose(1,2)
        pos=torch.nn.functional.interpolate(self.positions,size=(ph,pw),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)
        tokens=self.layers(self.embedding(tokens)+pos)
        dense=self.reconstruct(tokens).view(batch,ph,pw,5,5,self.channels).permute(0,5,1,3,2,4).reshape(batch,self.channels,ph*5,pw*5)[:,:,:height,:width]
        local=self.local(x.permute(0,2,3,1)).permute(0,3,1,2)
        return self.norm((dense+local).permute(0,2,3,1)).permute(0,3,1,2).contiguous()
