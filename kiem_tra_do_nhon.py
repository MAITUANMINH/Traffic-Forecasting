import math
from types import SimpleNamespace
import numpy as np
import torch
import util
from model import BigST, create_random_matrix, random_feature_map
from model_cai_tien import BigSTCaiTien

dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
P, H = 288, 12
test = np.load('data/pems_sub1000/short_term/test.npy').astype(np.float32)
T, N, _ = test.shape
slot = np.floor(test[:, 0, 1] * P + 1e-6).astype(int) % P
midnights = [t for t in range(2015 + H, T) if slot[t] == 0]
now = midnights[2] + 5 * 12 + 25 // 5                      # ngày 2, 05:25
x = torch.from_numpy(test[now - 11:now + 1][None]).to(dev).transpose(1, 2)

supports = [torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
            for a in util.load_adj('data/pems_sub1000/adj_pems.npy')]
cfg = SimpleNamespace(tau=0.25, num_layers=3, random_feature_dim=64, use_residual=True, use_bn=True,
                      use_spatial=False, use_long=True, dropout=0.3, time_num=288, week_num=7,
                      num_nodes=N, node_dim=32, time_dim=32, output_length=H, in_dim=3, hid_dim=32,
                      input_length=12)
models = {}
m = BigST(cfg, supports, torch.nonzero(supports[0] > 0)).to(dev)
m.load_state_dict(torch.load('checkpoint/bigst_B_BigST.pth', map_location=dev))
models['BigST gốc'] = m
cfg2 = SimpleNamespace(**vars(cfg), local_graph=True, predict_delta=True, local_sparse=False)
m2 = BigSTCaiTien(cfg2, supports, torch.nonzero(supports[0] > 0)).to(dev)
m2.load_state_dict(torch.load('checkpoint/bigst_C_AB.pth', map_location=dev))
models['BigST cải tiến'] = m2

for name, model in models.items():
    model.eval()
    with torch.no_grad():
        te = model.time_emb_layer[(x[:, :, -1, 1] * model.time_num).type(torch.LongTensor)]
        we = model.week_emb_layer[(x[:, :, -1, 2]).type(torch.LongTensor)]
        ne = model.node_emb_layer.unsqueeze(0).expand(1, -1, -1).transpose(1, 2).unsqueeze(-1)
        x_g = torch.cat([ne, te.transpose(1, 2).unsqueeze(-1), we.transpose(1, 2).unsqueeze(-1)], dim=1)
        v1 = model.W_1(x_g).permute(0, 2, 3, 1)[0, :, 0, :]
        v2 = model.W_2(x_g).permute(0, 2, 3, 1)[0, :, 0, :]
        q, k = v1 / math.sqrt(model.tau), v2 / math.sqrt(model.tau)
        A = torch.softmax(q @ k.T / math.sqrt(q.shape[-1]), dim=-1)          # ma trận chính xác
        seed = int(torch.ceil(torch.abs(torch.sum(v1) * 1e8)).to(torch.int32))
        Pm = create_random_matrix(cfg.random_feature_dim, q.shape[-1], seed=seed).to(dev)
        fq = random_feature_map(q[None, :, None, :], True, Pm)[0, :, 0, :]
        fk = random_feature_map(k[None, :, None, :], False, Pm)[0, :, 0, :]
        Ah = fq @ fk.T
        Ah = Ah / Ah.sum(dim=-1, keepdim=True)                                # xấp xỉ của BigST
        tv = (0.5 * (Ah - A).abs().sum(-1)).mean().item()
        top1 = A.max(dim=1).values.mean().item()
        n_hd = (-(A * (A + 1e-12).log()).sum(1)).exp().mean().item()
    print(f'{name}: trọng số lớn nhất mỗi hàng {top1 * 100:.2f}% (đều: {100 / N:.2f}%); '
          f'số nút hiệu dụng {n_hd:.0f}/{N}; sai số xấp xỉ TV = {tv:.3f}')