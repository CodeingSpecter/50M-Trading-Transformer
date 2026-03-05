"""
Direct training script for CandleTransformerGPT (~50M params).
Runs on GPU with mixed precision, checkpoints best model.
"""
import os, sys, time, math, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

# ============================================================
#  CONFIG
# ============================================================
CSV_FILE   = '10yr_market_data_36_assets/csv_files/BTC/BTC_1H.csv'
SEQ_LEN    = 256
BATCH_SIZE = 32          # 32 for 4GB VRAM (RTX 3050)
EPOCHS     = 50
LR         = 3e-4
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 2000
MIN_LR     = 1e-5
GRAD_CLIP  = 1.0
CKPT_PATH  = 'best_model.pth'

# ============================================================
#  SEED & DEVICE
# ============================================================
random.seed(42); np.random.seed(42)
torch.manual_seed(42); torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch: {torch.__version__}")
print(f"Device:  {device}")
if torch.cuda.is_available():
    print(f"GPU:     {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    mem = getattr(props, 'total_memory', None) or getattr(props, 'total_mem', 0)
    print(f"VRAM:    {mem/1024**3:.1f} GB")

# ============================================================
#  MODEL
# ============================================================
@dataclass
class Cfg:
    input_dim: int = 5
    d_model: int = 576
    num_heads: int = 12
    num_layers: int = 12
    d_ff: int = 2304
    max_seq_len: int = 256
    dropout_rate: float = 0.1
    output_dim: int = 4

class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d, self.nh, self.hd = c.d_model, c.num_heads, c.d_model // c.num_heads
        self.qkv = nn.Linear(c.d_model, c.d_model * 3)
        self.out = nn.Linear(c.d_model, c.d_model)
        self.ad = nn.Dropout(c.dropout_rate)
        self.rd = nn.Dropout(c.dropout_rate)
        self.register_buffer("mask", torch.triu(torch.ones(c.max_seq_len, c.max_seq_len), 1).bool())
    def forward(self, x):
        B,T,_ = x.size()
        q,k,v = self.qkv(x).chunk(3,-1)
        q = q.view(B,T,self.nh,self.hd).transpose(1,2)
        k = k.view(B,T,self.nh,self.hd).transpose(1,2)
        v = v.view(B,T,self.nh,self.hd).transpose(1,2)
        s = (q @ k.transpose(-2,-1)) / math.sqrt(self.hd)
        s = s.masked_fill(self.mask[:T,:T], float('-inf'))
        return self.rd(self.out((self.ad(s.softmax(-1)) @ v).transpose(1,2).contiguous().view(B,T,self.d)))

class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c.d_model,c.d_ff), nn.GELU(), nn.Linear(c.d_ff,c.d_model), nn.Dropout(c.dropout_rate))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model); self.attn = CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.d_model); self.ffn = FFN(c)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))

class CandleGPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.inp = nn.Linear(c.input_dim, c.d_model)
        self.pos = nn.Embedding(c.max_seq_len, c.d_model)
        self.drop = nn.Dropout(c.dropout_rate)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.num_layers)])
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.output_dim)
        self.apply(self._iw)
    def _iw(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding): nn.init.normal_(m.weight, 0, 0.02)
    def forward(self, x):
        B,T,_ = x.size()
        h = self.drop(self.inp(x) + self.pos(torch.arange(T, device=x.device)))
        for b in self.blocks: h = b(h)
        return self.head(self.ln(h))

# ============================================================
#  DATASET
# ============================================================
class OHLCVDataset(Dataset):
    def __init__(self, csv_file, seq_len, split, tr=0.8, vr=0.1, mean=None, std=None):
        df = pd.read_csv(csv_file)
        d = df[['open','high','low','close','volume']].values.astype(np.float32)
        n = len(d)
        te, ve = int(n*tr), int(n*(tr+vr))
        if split=='train':   self.data = d[:te]
        elif split=='val':   self.data = d[te:ve]
        else:                self.data = d[ve:]
        self.sl = seq_len
        self.mean = mean if mean is not None else np.mean(self.data, 0)
        self.std  = std  if std  is not None else np.std(self.data, 0) + 1e-8
        self.sd = (self.data - self.mean) / self.std
        print(f"  [{split:5s}] {len(self.data):>8,} candles -> {len(self):>7,} windows")
    def __len__(self): return max(0, len(self.sd) - self.sl - 1)
    def __getitem__(self, i):
        x = self.sd[i:i+self.sl]
        y = self.sd[i+1:i+self.sl+1, :4]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# ============================================================
#  BUILD
# ============================================================
print(f"\nLoading data from: {CSV_FILE}")
tr_ds = OHLCVDataset(CSV_FILE, SEQ_LEN, 'train')
vl_ds = OHLCVDataset(CSV_FILE, SEQ_LEN, 'val', mean=tr_ds.mean, std=tr_ds.std)
te_ds = OHLCVDataset(CSV_FILE, SEQ_LEN, 'test', mean=tr_ds.mean, std=tr_ds.std)
scaler_params = {'mean': tr_ds.mean, 'std': tr_ds.std}

tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
vl_dl = DataLoader(vl_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
te_dl = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
print(f"  Batches -> Train: {len(tr_dl)} | Val: {len(vl_dl)} | Test: {len(te_dl)}")

cfg = Cfg(max_seq_len=SEQ_LEN)
model = CandleGPT(cfg).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModel: {n_params/1e6:.2f}M parameters on {device}")

# ============================================================
#  OPTIMIZER & SCHEDULER
# ============================================================
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
total_steps = len(tr_dl) * EPOCHS
warmup = min(WARMUP_STEPS, int(0.1 * total_steps))

def lr_fn(step):
    if step < warmup: return step / max(1, warmup)
    p = (step - warmup) / max(1, total_steps - warmup)
    return max(MIN_LR/LR, 0.5*(1 + math.cos(math.pi * p)))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
print(f"Optimizer: AdamW | {warmup} warmup steps | {total_steps} total steps")

# ============================================================
#  TRAIN
# ============================================================
criterion = nn.MSELoss()
use_amp = torch.cuda.is_available()
scaler = torch.amp.GradScaler('cuda') if use_amp else None
print(f"AMP: {'ON' if use_amp else 'OFF'}")

best_val = float('inf')
history = {'train': [], 'val': [], 'lr': [], 'time': []}

print(f"\n{'='*70}")
print(f"  TRAINING START: {EPOCHS} epochs x {len(tr_dl)} batches = {total_steps} steps")
print(f"{'='*70}\n")

t0 = time.time()

for epoch in range(EPOCHS):
    ep_start = time.time()
    
    # --- Train ---
    model.train()
    tl, tb = 0.0, 0
    for bi, (x, y) in enumerate(tr_dl):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast('cuda', dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
        scheduler.step()
        tl += loss.item(); tb += 1
        if (bi+1) % 200 == 0:
            print(f"    batch {bi+1}/{len(tr_dl)} loss={loss.item():.5f} lr={optimizer.param_groups[0]['lr']:.2e}")

    avg_tl = tl / tb
    
    # --- Val ---
    model.eval()
    vl, vb = 0.0, 0
    with torch.no_grad():
        for x, y in vl_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    vl += criterion(model(x), y).item()
            else:
                vl += criterion(model(x), y).item()
            vb += 1
    avg_vl = vl / vb
    
    ep_time = time.time() - ep_start
    lr_now = optimizer.param_groups[0]['lr']
    history['train'].append(avg_tl)
    history['val'].append(avg_vl)
    history['lr'].append(lr_now)
    history['time'].append(ep_time)
    
    tag = ""
    if avg_vl < best_val:
        best_val = avg_vl
        torch.save({
            'epoch': epoch, 'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': cfg, 'val_loss': best_val, 'train_loss': avg_tl,
            'scaler_params': scaler_params, 'history': history
        }, CKPT_PATH)
        tag = " *BEST*"
    
    elapsed = time.time() - t0
    eta = (elapsed / (epoch+1)) * (EPOCHS - epoch - 1)
    print(f"Epoch {epoch+1:3d}/{EPOCHS} | Train: {avg_tl:.6f} | Val: {avg_vl:.6f} | "
          f"LR: {lr_now:.2e} | {ep_time:.0f}s | ETA: {eta/60:.0f}min{tag}")

total = time.time() - t0
print(f"\n{'='*70}")
print(f"  DONE in {total/60:.1f} min | Best val loss: {best_val:.6f}")
print(f"  Checkpoint: {CKPT_PATH}")
print(f"{'='*70}")

# --- Test ---
if os.path.exists(CKPT_PATH):
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    tl2, tb2 = 0.0, 0
    with torch.no_grad():
        for x, y in te_dl:
            x, y = x.to(device), y.to(device)
            tl2 += criterion(model(x), y).item(); tb2 += 1
    print(f"\nTest MSE:  {tl2/tb2:.6f}")
    print(f"Test RMSE: {math.sqrt(tl2/tb2):.6f}")
