import torch
from torch import nn, einsum
from einops import rearrange
from torch.nn.utils.weight_norm import weight_norm


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_key=64, dim_value=64, dropout=0.):
        super().__init__()
        self.scale = dim_key ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(dim, dim_key * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_key * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_value * heads, bias=False)
        self.to_out = nn.Linear(dim_value * heads, dim)
        self.attn_dropout = nn.Dropout(dropout)

        self.reset_parameter()

    def reset_parameter(self):
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        nn.init.xavier_uniform_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, x, mask=None):
        n, h = x.shape[-2], self.heads

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q, k, v = map(lambda t: rearrange(
            t, 'b n (h d) -> b h n d', h=h), (q, k, v))

        q = q * self.scale
        logits = einsum('b h i d, b h j d -> b h i j', q, k)

        if mask is not None:
            logits.masked_fill(mask == 0, -torch.inf)

        attn = logits.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        return self.to_out(out), attn


### Refer to DeepSecE ###
class TransformerLayer(nn.Module):

    def __init__(self, hid_dim, heads, dropout_rate, att_dropout=0.05):
        super().__init__()        
        self.attn = Attention(hid_dim, heads, hid_dim // heads, hid_dim // heads, att_dropout)        
        self.ffn = nn.Sequential(
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, hid_dim * 2),
            # nn.ReLU(),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid_dim * 2, hid_dim),
            nn.Dropout(dropout_rate)
            )
        self.layernorm = nn.LayerNorm(hid_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, mask=None):

        residual = x
        x = self.layernorm(x)  # pre-LN
        x, attn = self.attn(x, mask)
        x = self.dropout(x)
        x = residual + x

        residual = x
        x = self.ffn(x)
        x = residual + x

        return x, attn



### From chatGPT ###
class CustomTransformerLayer(nn.Module):
    def __init__(self, input_size, num_heads, feedforward_size, dropout_rate=0.1, need_weights=True):
        super(CustomTransformerLayer, self).__init__()
        self.transformer_layer = nn.TransformerEncoderLayer(d_model=input_size, nhead=num_heads, dim_feedforward=feedforward_size, dropout=dropout_rate, batch_first=False)
        self.layer_norm = nn.LayerNorm(input_size)
        self.need_weights = need_weights

    def forward(self, x):
        # 因为 batch_first=False, 所以要先调整维度顺序，从(batch_size, seq_len, emb_dim) 调整为 (seq_len, batch_size, emb_dim), 然后再输入 transformer layer.
        x = rearrange(x, 'b l e -> l b e')
        out, attn = self.transformer_layer(x, need_weights=self.need_weights)
        #out = self.layer_norm(out+x)
        out = rearrange(x, 'l b e -> b l e')
        return out, attn
        # out.shape = [batch_size, seq_len, emb_dim]
        # attn.shape = [batch_size, target_seq_len, source_seq_len]

'''
# Bilinear Attention Network
class BilinearAttentionNetwork(nn.Module):
    def __init__(self, input_dim):
        super(BilinearAttentionNetwork, self).__init__()
        hidden_dim = input_dim // 2
        self.bilinear = nn.Bilinear(input_dim, input_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x1, x2):
        x = self.bilinear(x1, x2)
        x = torch.tanh(x)
        x = self.fc(x)
        alpha = torch.softmax(x, dim=1)
        x1_weighted = torch.mul(alpha, x1)
        x2_weighted = torch.mul(alpha, x2)
        x1_sum = torch.sum(x1_weighted, dim=1)
        x2_sum = torch.sum(x2_weighted, dim=1)
        x = torch.cat([x1_sum, x2_sum], dim=1)
        return x
'''

class BilinearAttentionNetwork(nn.Module):
    def __init__(self, input_dim):
        super(BilinearAttentionNetwork, self).__init__()
        self.weight = nn.Parameter(torch.Tensor(input_dim, input_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x1, x2):
        # 计算注意力向量
        attn_vec = torch.matmul(x1, self.weight).matmul(x2.transpose(0,1))
        # 对x1和x2进行加权平均池化
        joint_features = torch.cat([x1, x2], dim=1)
        attention_scores = torch.softmax(attn_vec, dim=1)
        pooled = torch.matmul(attention_scores, joint_features) # (bs, input_dim * 2)
        return pooled
    

class MLPLayer(nn.Module):
    
    def __init__(self, in_dim, hid_dim, num_classes, dropout_rate=0.):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(in_dim, hid_dim),
                                nn.ReLU(),
                                nn.Dropout(p=dropout_rate),
                                nn.Linear(hid_dim, num_classes)
                            )
        
    def forward(self, x):
        return self.layer(x)


class MLPLayerInside(nn.Module):

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(in_dim, hid_dim),
                                nn.ReLU(),
                                nn.Linear(hid_dim, hid_dim),
                                nn.ReLU(),
                                nn.Linear(hid_dim, out_dim)
                            )

    def forward(self, x):
        return self.layer(x)


'''
From DrugBAN
'''
class BANLayer(nn.Module):
    def __init__(self, v_dim, q_dim, h_dim, h_out, act='ReLU', dropout=0.2, k=3):
        super(BANLayer, self).__init__()

        self.c = 32
        self.k = k
        self.v_dim = v_dim
        self.q_dim = q_dim
        self.h_dim = h_dim
        self.h_out = h_out

        self.v_net = FCNet([v_dim, h_dim * self.k], act=act, dropout=dropout)
        self.q_net = FCNet([q_dim, h_dim * self.k], act=act, dropout=dropout)
        # self.dropout = nn.Dropout(dropout[1])
        if 1 < k:
            self.p_net = nn.AvgPool1d(self.k, stride=self.k)

        if h_out <= self.c:
            self.h_mat = nn.Parameter(torch.Tensor(1, h_out, 1, h_dim * self.k).normal_())
            self.h_bias = nn.Parameter(torch.Tensor(1, h_out, 1, 1).normal_())
        else:
            self.h_net = weight_norm(nn.Linear(h_dim * self.k, h_out), dim=None)

        self.bn = nn.BatchNorm1d(h_dim)

    def attention_pooling(self, v, q, att_map):
        fusion_logits = torch.einsum('bvk,bvq,bqk->bk', (v, att_map, q))
        if 1 < self.k:
            fusion_logits = fusion_logits.unsqueeze(1)  # b x 1 x d
            fusion_logits = self.p_net(fusion_logits).squeeze(1) * self.k  # sum-pooling
        return fusion_logits

    def forward(self, v, q, softmax=False):
        v_num = v.size(1)
        q_num = q.size(1)
        if self.h_out <= self.c:
            v_ = self.v_net(v)
            q_ = self.q_net(q)
            att_maps = torch.einsum('xhyk,bvk,bqk->bhvq', (self.h_mat, v_, q_)) + self.h_bias
        else:
            v_ = self.v_net(v).transpose(1, 2).unsqueeze(3)
            q_ = self.q_net(q).transpose(1, 2).unsqueeze(2)
            d_ = torch.matmul(v_, q_)  # b x h_dim x v x q
            att_maps = self.h_net(d_.transpose(1, 2).transpose(2, 3))  # b x v x q x h_out
            att_maps = att_maps.transpose(2, 3).transpose(1, 2)  # b x h_out x v x q
        if softmax:
            p = nn.functional.softmax(att_maps.view(-1, self.h_out, v_num * q_num), 2)
            att_maps = p.view(-1, self.h_out, v_num, q_num)
        logits = self.attention_pooling(v_, q_, att_maps[:, 0, :, :])
        for i in range(1, self.h_out):
            logits_i = self.attention_pooling(v_, q_, att_maps[:, i, :, :])
            logits += logits_i
        logits = self.bn(logits)
        return logits, att_maps
    

class FCNet(nn.Module):
    """Simple class for non-linear fully connect network
    Modified from https://github.com/jnhwkim/ban-vqa/blob/master/fc.py
    """

    def __init__(self, dims, act='ReLU', dropout=0):
        super(FCNet, self).__init__()

        layers = []
        for i in range(len(dims) - 2):
            in_dim = dims[i]
            out_dim = dims[i + 1]
            if 0 < dropout:
                layers.append(nn.Dropout(dropout))
            layers.append(weight_norm(nn.Linear(in_dim, out_dim), dim=None))
            if '' != act:
                layers.append(getattr(nn, act)())
        if 0 < dropout:
            layers.append(nn.Dropout(dropout))
        layers.append(weight_norm(nn.Linear(dims[-2], dims[-1]), dim=None))
        if '' != act:
            layers.append(getattr(nn, act)())

        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
