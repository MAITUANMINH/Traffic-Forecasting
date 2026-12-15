"""
Cuối kỳ: giải thích mô hình bằng XAI (Explainable AI) cho BigST gốc và bản cải tiến A+B.

Ba phân tích, đều chạy trên checkpoint đã huấn luyện, không huấn luyện lại:

  1. Tầm quan trọng đặc trưng theo hoán vị (permutation importance, Breiman 2001):
     hoán vị một nhóm đầu vào giữa các cửa sổ khác nhau rồi đo MAE tăng bao nhiêu.
     Bốn nhóm: tốc độ 12 bước gần nhất, giờ trong ngày và thứ, h_long (LSFE), h_pe (chu kỳ).
     Đối chiếu với thí nghiệm loại bỏ thành phần (Figure 3 của bài báo, và kết quả của em).

  2. Gán thuộc tính bằng tích phân gradient (Integrated Gradients, Sundararajan et al. 2017):
     giải thích MỘT dự báo 60 phút tại một cảm biến: mỗi giá trị tốc độ trong 12 bước x 1.000 nút
     đóng góp bao nhiêu dặm/giờ vào kết quả. Đường cơ sở = tốc độ trung bình toàn mạng.
     Trả lời: mô hình nhìn vào thời điểm nào, và vào cảm biến nào (chính nó, nút kề trên đường, nút xa)?

  3. Đồ thị học được: tính ma trận chú ý chính xác A (công thức 9-11 của bài báo) từ embedding đã học,
     đo bao nhiêu trọng số rơi vào các nút kề trên mạng đường thật so với mức ngẫu nhiên.

Ví dụ:
    python -X utf8 giai_thich_xai.py --sensor 6072 --day 2 --time 05:25
    python -X utf8 giai_thich_xai.py --sensor 217 --day 1 --time 06:55 --windows 100

Kết quả: results/xai_tam_quan_trong.png, results/xai_ig_<mã cảm biến>.png, results/xai_tom_tat.txt
"""
import argparse
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

import util
from model import BigST
from model_cai_tien import BigSTCaiTien

parser = argparse.ArgumentParser()
parser.add_argument('--sensor', type=int, default=6072, help='mã cảm biến trong bộ California đầy đủ')
parser.add_argument('--day', type=int, default=2, help='ngày thứ mấy của tập test (tính từ 0)')
parser.add_argument('--time', type=str, default='05:25', help='giờ "bây giờ" dạng HH:MM')
parser.add_argument('--windows', type=int, default=300, help='số cửa sổ dùng cho phân tích hoán vị')
parser.add_argument('--repeats', type=int, default=2, help='số lần hoán vị mỗi cửa sổ')
parser.add_argument('--ig_steps', type=int, default=50, help='số bước xấp xỉ tích phân của Integrated Gradients')
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--data_path', type=str, default='data/pems_sub1000/short_term')
parser.add_argument('--adjdata', type=str, default='data/pems_sub1000/adj_pems.npy')
parser.add_argument('--feat_path', type=str, default='data/pems_sub1000/features')
parser.add_argument('--bigst_ckpt', type=str, default='checkpoint/bigst_B_BigST.pth')
parser.add_argument('--cai_tien_ckpt', type=str, default='checkpoint/bigst_C_AB.pth')
parser.add_argument('--min_t', type=int, default=2015)
args = parser.parse_args()

dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
P, H = 288, 12
os.makedirs('results', exist_ok=True)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(s)


def line(c='='):
    say(c * 72)


# ============================== Dữ liệu ==============================
train = np.load(os.path.join(args.data_path, 'train.npy'), mmap_mode='r')
mean, std = float(train[..., 0].mean()), float(train[..., 0].std())
del train
test = np.load(os.path.join(args.data_path, 'test.npy')).astype(np.float32)
raw = test[..., 0].copy()                                   # tốc độ gốc (dặm/giờ)
test[..., 0] = (test[..., 0] - mean) / std
feats = np.load(os.path.join(args.feat_path, 'test.npy'), mmap_mode='r')   # đặc trưng LSFE tính sẵn
T, N, _ = test.shape

node_ids_path = os.path.join(os.path.dirname(os.path.normpath(args.data_path)), 'node_ids.npy')
node_ids = np.load(node_ids_path) if os.path.exists(node_ids_path) else np.arange(N)
hit = np.where(node_ids == args.sensor)[0]
if len(hit) == 0:
    sys.exit(f'Cảm biến {args.sensor} không nằm trong tập con 1.000 nút.')
node = int(hit[0])

slot = np.floor(test[:, 0, 1] * P + 1e-6).astype(int) % P
midnights = [t for t in range(args.min_t + H, T) if slot[t] == 0]
day = min(max(args.day, 0), len(midnights) - 1)
hh, mm = map(int, args.time.split(':'))
now = min(max(midnights[day] + hh * 12 + mm // 5, args.min_t), T - H - 1)

# ============================== Mô hình (giống demo.py) ==============================
adj_mx = util.load_adj(args.adjdata)
supports = [torch.tensor(np.asarray(a), dtype=torch.float32, device=dev) for a in adj_mx]
road = supports[0]                                           # ma trận kề đường đã chuẩn hóa D^-1 A
cfg = SimpleNamespace(tau=0.25, num_layers=3, random_feature_dim=64, use_residual=True, use_bn=True,
                      use_spatial=False, use_long=True, dropout=0.3, time_num=288, week_num=7,
                      num_nodes=N, node_dim=32, time_dim=32, output_length=H, in_dim=3, hid_dim=32,
                      input_length=12)
models = {}
m_goc = BigST(cfg, supports, torch.nonzero(supports[0] > 0)).to(dev)
m_goc.load_state_dict(torch.load(args.bigst_ckpt, map_location=dev))
models['BigST gốc'] = m_goc
if os.path.exists(args.cai_tien_ckpt):
    cfg_ct = SimpleNamespace(**vars(cfg), local_graph=True, predict_delta=True, local_sparse=False)
    m_ct = BigSTCaiTien(cfg_ct, supports, torch.nonzero(supports[0] > 0)).to(dev)
    m_ct.load_state_dict(torch.load(args.cai_tien_ckpt, map_location=dev))
    models['BigST cải tiến (A+B)'] = m_ct
for m in models.values():
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)


def get_window(t):
    """Cửa sổ 12 bước kết thúc tại t: x (1, N, 12, 3), f (1, N, 44)."""
    x = torch.from_numpy(test[t - 11:t + 1][None]).to(dev).transpose(1, 2)
    f = torch.from_numpy(np.array(feats[t:t + 1], dtype=np.float32)).to(dev)
    return x, f


@torch.no_grad()
def predict(model, x, f):
    y = model(x, f)[0]                                       # (1, N, 12), chuẩn hóa
    return (y[0] * std + mean).cpu().numpy()                 # (N, 12), dặm/giờ


# ============================== 1. Tầm quan trọng đặc trưng theo hoán vị ==============================
GROUPS = {'Tốc độ 12 bước gần nhất': 'speed',
          'Giờ trong ngày và thứ': 'time',
          'Đặc trưng dài hạn h_long': 'long',
          'Đặc trưng chu kỳ h_pe': 'pe'}


def thay_nhom(x, f, x2, f2, kind):
    """Lấy nhóm đầu vào `kind` từ cửa sổ khác (x2, f2), giữ nguyên phần còn lại."""
    x, f = x.clone(), f.clone()
    if kind == 'speed':
        x[..., 0] = x2[..., 0]
    elif kind == 'time':
        x[..., 1:] = x2[..., 1:]
    elif kind == 'long':
        f[..., :32] = f2[..., :32]
    elif kind == 'pe':
        f[..., 32:] = f2[..., 32:]
    return x, f


valid_ts = np.arange(args.min_t, T - H)
rng0 = np.random.RandomState(0)
ts = np.sort(rng0.choice(valid_ts, size=min(args.windows, len(valid_ts)), replace=False))


def tam_quan_trong(model):
    rng = np.random.RandomState(1)
    base, perm = [], {k: [] for k in GROUPS}
    for t in ts:
        x, f = get_window(int(t))
        truth = raw[t + 1:t + 1 + H].T                       # (N, 12)
        base.append(np.abs(predict(model, x, f) - truth).mean())
        for _ in range(args.repeats):
            t2 = int(ts[rng.randint(len(ts))])
            while abs(t2 - int(t)) < P:                      # lấy cửa sổ cách ít nhất 1 ngày
                t2 = int(ts[rng.randint(len(ts))])
            x2, f2 = get_window(t2)
            for name, kind in GROUPS.items():
                xm, fm = thay_nhom(x, f, x2, f2, kind)
                perm[name].append(np.abs(predict(model, xm, fm) - truth).mean())
    b = float(np.mean(base))
    return b, {k: float(np.mean(v)) for k, v in perm.items()}


line()
say(f' XAI 1: TẦM QUAN TRỌNG ĐẶC TRƯNG THEO HOÁN VỊ ({len(ts)} cửa sổ test, {args.repeats} lần hoán vị mỗi cửa sổ)')
line()
imp = {}
for mname, model in models.items():
    b, pm = tam_quan_trong(model)
    imp[mname] = (b, pm)
    say(f'{mname}: MAE khi giữ nguyên đầu vào = {b:.4f}')
    for k, v in pm.items():
        say(f'   hoán vị "{k}": MAE {v:.4f}  (tăng {v - b:+.4f} = {(v - b) / b * 100:+.1f}%)')

# ============================== 2. Integrated Gradients cho một dự báo ==============================


def tich_phan_gradient(model, x, f, nd, steps):
    """Attribution của dự báo 60 phút tại nút nd theo tốc độ đầu vào (N, 12), đơn vị dặm/giờ.
    Đường cơ sở: tốc độ chuẩn hóa = 0, tức tốc độ trung bình toàn mạng; kênh giờ/thứ giữ nguyên."""
    x0 = x[..., 0].detach()                                  # (1, N, 12)
    rest = x[..., 1:].detach()
    grad_sum = torch.zeros_like(x0)
    for k in range(steps):
        a = (k + 0.5) / steps
        xa0 = (a * x0).clone().requires_grad_(True)
        xin = torch.cat([xa0.unsqueeze(-1), rest], dim=-1)
        out = model(xin, f)[0][0, nd, H - 1] * std
        out.backward()
        grad_sum += xa0.grad
    attr = (grad_sum / steps * x0)[0]                        # (N, 12)
    with torch.no_grad():
        f1 = model(x, f)[0][0, nd, H - 1].item() * std
        xb = torch.cat([torch.zeros_like(x0).unsqueeze(-1), rest], dim=-1)
        f0 = model(xb, f)[0][0, nd, H - 1].item() * std
    return attr.cpu().numpy(), f1, f0


def chia_nhom(attr, nd, nbr):
    a = np.abs(attr).sum(axis=1)                             # (N,) độ lớn đóng góp của từng nút
    tot = a.sum()
    oth = ~nbr
    oth[nd] = False
    return (a[nd] / tot, a[nbr].sum() / tot, a[oth].sum() / tot,
            a[nbr].mean() / max(a[oth].mean(), 1e-12), a)


line()
say(f' XAI 2: GIẢI THÍCH MỘT DỰ BÁO - cảm biến {args.sensor}, ngày {day}, giờ {args.time}')
say('        (dự báo tốc độ 60 phút tới; đường cơ sở = tốc độ trung bình toàn mạng)')
line()
x_now, f_now = get_window(now)
truth_now = raw[now + 1:now + 1 + H, node]
nbr = (road[node] > 0).cpu().numpy().copy()
nbr[node] = False
say(f'Thực tế sau 60 phút: {truth_now[-1]:.1f} dặm/giờ; tốc độ hiện tại: {raw[now, node]:.1f}; '
    f'số nút kề trên đường: {int(nbr.sum())}')
ig = {}
for mname, model in models.items():
    attr, f1, f0 = tich_phan_gradient(model, x_now, f_now, node, args.ig_steps)
    own = attr[node]                                         # (12,)
    s_self, s_nbr, s_oth, ratio, a = chia_nhom(attr, node, nbr.copy())
    sai_lech = abs(attr.sum() - (f1 - f0)) / max(abs(f1 - f0), 1e-9) * 100
    ig[mname] = (own, s_self, s_nbr, s_oth)
    say(f'{mname}: dự báo 60 phút = {f1:.1f}; với đường cơ sở = {f0:.1f}; tổng attribution = {attr.sum():+.2f} '
        f'(so với {f1 - f0:+.2f}, lệch {sai_lech:.1f}% - nên dưới 10%)')
    say(f'   Bước đóng góp nhiều nhất của chính cảm biến: {-5 * (11 - int(np.argmax(np.abs(own))))} phút '
        f'({own[int(np.argmax(np.abs(own)))]:+.2f} dặm/giờ)')
    say(f'   Chia sẻ |attribution|: chính nó {s_self * 100:.1f}%, nút kề trên đường {s_nbr * 100:.1f}%, '
        f'các nút còn lại {s_oth * 100:.1f}%')
    say(f'   Mỗi nút kề đóng góp trung bình gấp {ratio:.1f} lần một nút không kề')
    order = [i for i in np.argsort(-a) if i != node][:5]
    say('   5 cảm biến khác ảnh hưởng nhiều nhất: ' + ', '.join(
        f'{int(node_ids[i])}{" (kề)" if nbr[i] else ""}' for i in order))

# ============================== 3. Đồ thị học được so với mạng đường ==============================


@torch.no_grad()
def ma_tran_chu_y(model, x):
    """Ma trận chú ý chính xác A (N x N) theo công thức 9-11, từ embedding đã học tại thời điểm x."""
    time_emb = model.time_emb_layer[(x[:, :, -1, 1] * model.time_num).type(torch.LongTensor)]
    week_emb = model.week_emb_layer[(x[:, :, -1, 2]).type(torch.LongTensor)]
    node_emb = model.node_emb_layer.unsqueeze(0).expand(1, -1, -1).transpose(1, 2).unsqueeze(-1)
    time_emb = time_emb.transpose(1, 2).unsqueeze(-1)
    week_emb = week_emb.transpose(1, 2).unsqueeze(-1)
    x_g = torch.cat([node_emb, time_emb, week_emb], dim=1)
    v1 = model.W_1(x_g).permute(0, 2, 3, 1)[0, :, 0, :]
    v2 = model.W_2(x_g).permute(0, 2, 3, 1)[0, :, 0, :]
    q, k = v1 / math.sqrt(model.tau), v2 / math.sqrt(model.tau)
    return torch.softmax(q @ k.T / math.sqrt(q.shape[-1]), dim=-1)


line()
say(' XAI 3: ĐỒ THỊ HỌC ĐƯỢC SO VỚI MẠNG ĐƯỜNG THẬT')
line()
road_nb = (road > 0).clone()
road_nb.fill_diagonal_(False)
chance = (road_nb.sum(1).float() / N).mean().item()
for mname, model in models.items():
    A = ma_tran_chu_y(model, x_now)
    mass = (A * road_nb).sum(1).mean().item()
    A2 = A.clone()
    A2.fill_diagonal_(0)
    top5 = A2.topk(5, dim=1).indices
    prec = torch.gather(road_nb, 1, top5).float().mean().item()
    say(f'{mname}: trọng số chú ý rơi vào nút kề trên đường = {mass * 100:.2f}% '
        f'(nếu chú ý đều: {chance * 100:.2f}%, gấp {mass / chance:.1f} lần); '
        f'trong 5 nút được chú ý nhất, {prec * 100:.1f}% là nút kề trên đường; '
        f'trọng số tự chú ý {A.diag().mean().item() * 100:.2f}%')
    t5 = A2[node].topk(5).indices.cpu().numpy()
    say('   5 nút cảm biến ' + str(args.sensor) + ' chú ý nhiều nhất: ' + ', '.join(
        f'{int(node_ids[i])}{" (kề)" if nbr[i] else ""}' for i in t5))

# ============================== Hình ==============================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

names = list(models)
colors = ['tab:blue', 'tab:green']

fig, ax = plt.subplots(figsize=(8, 4.2))
labels = list(GROUPS)
w = 0.38
for j, mname in enumerate(names):
    b, pm = imp[mname]
    ax.bar(np.arange(len(labels)) + (j - (len(names) - 1) / 2) * w, [(pm[k] - b) / b * 100 for k in labels],
           w, label=mname, color=colors[j])
ax.set_xticks(np.arange(len(labels)))
ax.set_xticklabels([l.replace(' ', '\n', 2) for l in labels], fontsize=8)
ax.set_ylabel('MAE tăng khi hoán vị nhóm đầu vào (%)')
ax.grid(True, axis='y', alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig('results/xai_tam_quan_trong.png', dpi=200)
plt.close(fig)

fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.6 * len(names)), squeeze=False)
mins = [-5 * (11 - i) for i in range(12)]
for r, mname in enumerate(names):
    own, s_self, s_nbr, s_oth = ig[mname]
    axes[r, 0].bar(mins, own, width=4, color=colors[r])
    axes[r, 0].axhline(0, color='black', lw=0.8)
    axes[r, 0].set_title(f'{mname}: đóng góp của tốc độ chính cảm biến {args.sensor}', fontsize=9)
    axes[r, 0].set_xlabel('Phút so với "bây giờ"')
    axes[r, 0].set_ylabel('Đóng góp vào dự báo 60 phút (dặm/giờ)')
    axes[r, 1].bar(['Chính nó', 'Nút kề\ntrên đường', 'Các nút\ncòn lại'],
                   [s_self * 100, s_nbr * 100, s_oth * 100], color=colors[r])
    axes[r, 1].set_title(f'{mname}: chia sẻ độ lớn đóng góp', fontsize=9)
    axes[r, 1].set_ylabel('%')
    for a_ in axes[r]:
        a_.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'results/xai_ig_{args.sensor}.png', dpi=200)
plt.close(fig)

with open('results/xai_tom_tat.txt', 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(LOG))
say('')
say(f'Đã lưu: results/xai_tam_quan_trong.png, results/xai_ig_{args.sensor}.png, results/xai_tom_tat.txt')