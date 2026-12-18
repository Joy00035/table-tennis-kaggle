"""Compact official-train adaptations of FM, typed graph attention and LSTM/RelGAT."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run_clean_joint as joint


class PrefixEmbedding(nn.Module):
    def __init__(self,seen):
        super().__init__()
        self.register_buffer("seen",seen)
        self.register_buffer("offsets",torch.tensor(np.cumsum([0]+[n+1 for n in joint.SIZES[:-1]])))
        self.token = nn.Embedding(sum(n+1 for n in joint.SIZES),8)
        self.player = nn.Embedding(len(seen),32,padding_idx=0)
        self.context = nn.Linear(9,32)

    def parts(self,tokens,players,context):
        players = players.masked_fill((players<1)|(players>=len(self.seen)),0)
        players = players.masked_fill(~self.seen[players],0)
        if self.training:
            players = players.masked_fill(torch.rand(players.shape)<.3,0)
        emb = self.token(tokens+self.offsets)*tokens.ne(0).unsqueeze(-1)
        pl = self.player(players)
        ctx = self.context(context)
        return emb,pl,ctx


class FeatureFields(PrefixEmbedding):
    def __init__(self,seen):
        super().__init__(seen)
        self.history = nn.Sequential(nn.Linear(56,32),nn.LayerNorm(32),nn.GELU())
        self.field_types = nn.Parameter(torch.randn(1,10,32)*.02)

    def fields(self,tokens,players,context):
        emb,pl,ctx = self.parts(tokens,players,context)
        return torch.cat([self.history(emb.transpose(1,2).flatten(2)),pl,ctx[:,None]],1)+self.field_types


class InteractionFM(FeatureFields):
    def __init__(self,seen,distillation=False):
        super().__init__(seen)
        self.norm = nn.LayerNorm(32)
        self.deep = nn.Sequential(nn.Linear(320,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,32),nn.GELU())
        self.heads = nn.ModuleList([nn.Linear(32,n) for n in (19,10,1)])
        self.interaction = nn.ModuleList([nn.Linear(32,n,bias=False) for n in (19,10,1)])
        self.distill_projection = nn.ModuleList([nn.Linear(32,32) for _ in range(3)]) if distillation else nn.ModuleList()

    def forward(self,tokens,players,context):
        fields = self.norm(self.fields(tokens,players,context))
        pair = .5*(fields.sum(1).square()-fields.square().sum(1))/10
        h = self.deep(fields.flatten(1))
        return [head(h)+cross(pair) for head,cross in zip(self.heads,self.interaction)],h


class TypedLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Parameter(torch.randn(3,10,32,32)*.08)
        self.bias = nn.Parameter(torch.zeros(9,4))
        groups = torch.tensor([0]*7+[1]*2+[2])
        self.register_buffer("relations",groups[:,None]*3+groups[None])
        self.norm = nn.LayerNorm(32)
        self.ff = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,32))
        self.out = nn.Linear(32,32)

    def forward(self,h):
        x = self.norm(h)
        q,k,v = [torch.einsum("bni,nij->bnj",x,m).reshape(-1,10,4,8).transpose(1,2) for m in self.qkv]
        bias = self.bias[self.relations].permute(2,0,1)[None]
        value = F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=.15 if self.training else 0.)
        h = h+F.dropout(self.out(value.transpose(1,2).flatten(2)),.15,self.training)
        return h+self.ff(h)


class HGTLite(FeatureFields):
    def __init__(self,seen):
        super().__init__(seen)
        self.layers = nn.ModuleList([TypedLayer(),TypedLayer()])
        self.output = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,32),nn.GELU(),nn.Dropout(.15))
        self.heads = nn.ModuleList([nn.Linear(32,n) for n in (19,10,1)])

    def forward(self,tokens,players,context):
        fields = self.fields(tokens,players,context)
        for layer in self.layers:
            fields = layer(fields)
        h = self.output(fields.mean(1))
        return [head(h) for head in self.heads],h


class RelLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.qkv = nn.Linear(32,96)
        self.bias = nn.Parameter(torch.zeros(4,4))
        self.output = nn.Linear(32,32)
        self.ff = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,32))

    def forward(self,h,positions,valid):
        q,k,v = [a.reshape(-1,7,4,8).transpose(1,2) for a in self.qkv(self.norm(h)).chunk(3,dim=-1)]
        distance = positions[:,:,None]-positions[:,None,:]
        relation = torch.where(distance%2==0,1,2)
        relation = torch.where(distance==0,0,relation)
        relation = torch.where((positions[:,None,:]==1)&(distance>0),3,relation)
        bias = self.bias[relation].permute(0,3,1,2)
        allowed = (distance>=0)&valid[:,None,:]
        bias = bias.masked_fill(~allowed[:,None],-1e4)
        attention = F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=.15 if self.training else 0.)
        h = h+F.dropout(self.output(attention.transpose(1,2).flatten(2)),.15,self.training)
        h = h+self.ff(h)
        return h*valid[:,:,None]


class DualRelGAT(PrefixEmbedding):
    def __init__(self,seen):
        super().__init__(seen)
        self.stroke = nn.Sequential(nn.Linear(56,32),nn.LayerNorm(32),nn.GELU())
        self.lstm = nn.LSTM(32,32,batch_first=True)
        self.graph = nn.ModuleList([RelLayer(),RelLayer()])
        self.main = nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Dropout(.15))
        self.winner = nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Dropout(.15))
        self.heads = nn.ModuleList([nn.Linear(32,n) for n in (19,10,1)])

    def forward(self,tokens,players,context):
        emb,pl,ctx = self.parts(tokens,players,context)
        # Order observed strokes chronologically, retaining serve when outside the last six.
        order = torch.tensor([0,6,5,4,3,2,1])
        stroke = self.stroke(emb[:,order].flatten(2))
        length = context[:,0].expm1().round().long()
        position = torch.cat([torch.ones(len(tokens),1,dtype=torch.long),length[:,None]+torch.arange(-5,1)[None]],1)
        valid = position>0
        valid[:,0] = length>6
        permutation = (torch.arange(7)[None]+(~valid)*7).argsort(dim=1,stable=True)
        stroke = stroke.gather(1,permutation[:,:,None].expand(-1,-1,32))
        position = position.gather(1,permutation)
        valid = valid.gather(1,permutation)
        lengths = valid.sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(stroke,lengths,batch_first=True,enforce_sorted=False)
        _,(hidden,_) = self.lstm(packed)
        graph = stroke
        for layer in self.graph:
            graph = layer(graph,position,valid)
        last = graph[torch.arange(len(tokens)),lengths-1]
        other = torch.cat([pl.flatten(1),ctx],1)
        main = self.main(torch.cat([hidden[0],other],1))
        win = self.winner(torch.cat([last,other],1))
        return [self.heads[0](main),self.heads[1](main),self.heads[2](win)],(main+win)/2


def make_model(kind,seen):
    if kind=="distill":
        return InteractionFM(seen,distillation=True)
    return {"fm":InteractionFM,"hgt":HGTLite,"dual":DualRelGAT}[kind](seen)
