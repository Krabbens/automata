"""Windowed-only attention (no long-range) — isolate value of local context."""
from __future__ import annotations
import argparse, math, time, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten
from shakespeare import make_loader as shk_loader_fn, evaluate as shk_evaluate

class WindowAttn(nn.Module):
    def __init__(self, dim, n_heads=4, window=32):
        super().__init__()
        self.dim, self.n_heads, self.head_dim, self.window = dim, n_heads, dim//n_heads, window
        self.scale = (dim//n_heads)**-0.5
        self.q_proj, self.k_proj, self.v_proj = [nn.Linear(dim, dim, bias=False) for _ in range(3)]
        self.out_proj = nn.Linear(dim, dim, bias=False)
    def __call__(self, x):
        B, L, D = x.shape; H = self.n_heads; Dh = self.head_dim; W = self.window
        q = self.q_proj(x).reshape(B, L, H, Dh).transpose(0,2,1,3)
        k = self.k_proj(x).reshape(B, L, H, Dh).transpose(0,2,1,3)
        v = self.v_proj(x).reshape(B, L, H, Dh).transpose(0,2,1,3)
        scores = q @ k.transpose(0,1,3,2) * self.scale
        r = mx.arange(L)[:,None] - mx.arange(L)[None,:]
        scores = scores + mx.where((r>=0)&(r<W), 0.0, -float('inf'))[None,None,:,:]
        return self.out_proj((mx.softmax(scores,-1)@v).transpose(0,2,1,3).reshape(B,L,D))

class Block(nn.Module):
    def __init__(self, dim, window=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim); self.attn = WindowAttn(dim, window=window)
        self.ln2 = nn.LayerNorm(dim)
        ffn = dim*4
        self.gate = nn.Linear(dim, ffn, bias=False)
        self.up = nn.Linear(dim, ffn, bias=False)
        self.down = nn.Linear(ffn, dim, bias=False)
    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.down(nn.silu(self.gate(x))*self.up(self.ln2(x)))

class WindowLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4, window=32):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = [Block(dim, window) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(dim); self.head = nn.Linear(dim, vocab_size)
        self.dim = dim
    def __call__(self, tokens):
        B, L = tokens.shape
        x = self.tok(tokens)*math.sqrt(self.dim)+self.pos(mx.arange(L)[None,:])
        for b in self.blocks: x = b(x)
        return self.head(self.ln_f(x))

def train(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn('train', 1, 64, args.seed)
    model = WindowLM(vocab_size=loader.vocab_size, window=args.window)
    p = sum(v.size for _,v in tree_flatten(model.parameters()))
    print(f'window_lm dim=64 L=4 window={args.window} params={p}')
    opt = optim.AdamW(args.lr)
    train_loader = shk_loader_fn('train', args.batch_size, args.seq_len, args.seed)
    start, step = time.time(), 0
    while step==0 or time.time()-start<args.time_budget:
        tokens,_,epoch = next(train_loader)
        loss, grads = nn.value_and_grad(model, lambda m: nn.losses.cross_entropy(m(tokens)[:,:-1], tokens[:,1:], reduction='mean'))(model)
        grads,_ = optim.clip_grad_norm(grads, 1.0); opt.update(model, grads); mx.eval(model.parameters()); step+=1
        if step%20==0: print(f'step={step} loss={float(loss):.4f} elapsed={time.time()-start:.1f}s')
    val = shk_evaluate(model, args.batch_size, args.seq_len, 'val')['bpc']
    print(f'final: steps={step} val_bpc={val:.3f}')

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--window', type=int, default=32)
    p.add_argument('--seq-len', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--time-budget', type=float, default=300)
    p.add_argument('--seed', type=int, default=1337)
    train(p.parse_args())
