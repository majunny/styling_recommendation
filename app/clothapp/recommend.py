import os, json, math, argparse
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models


# -----------------------------
# Utils
# -----------------------------
def softmax(x, T=0.05):
    x = x / max(T, 1e-8)
    x = x - x.max()
    ex = np.exp(x)
    return ex / (ex.sum() + 1e-12)

def l2norm_rows(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

def l2norm_vec(x):
    return x / (np.linalg.norm(x) + 1e-12)

def project_to_gnn_auto(e_cnn, Z_cnn, Z_gnn, max_k=50, T=0.05, mass=0.8):
    """
    e_cnn: (128,) normalized
    Z_cnn: (N,128) normalized
    Z_gnn: (N,128) normalized
    returns: g (128,) normalized, used_k (int)
    """
    sims = Z_cnn @ e_cnn
    idx_all = np.argsort(-sims)[:max_k]
    w_all = softmax(sims[idx_all], T=T)
    c = np.cumsum(w_all)
    used_k = int(np.searchsorted(c, mass) + 1)

    idx = idx_all[:used_k]
    w = w_all[:used_k]
    w = w / (w.sum() + 1e-12)

    g = (Z_gnn[idx] * w[:, None]).sum(axis=0)
    g = l2norm_vec(g)
    return g, used_k

def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-x)))


# -----------------------------
# CNN model
# -----------------------------
class FashionEmbeddingNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, emb)
    def forward(self, x):
        return self.backbone(x)

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def embed_image(path, model, device):
    img = Image.open(path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        e = model(x)[0]
    e = F.normalize(e, dim=0).cpu().numpy().astype(np.float32)
    return e


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True, help="새 옷 이미지 경로")
    ap.add_argument("--topk", type=int, default=10, help="추천 개수")
    ap.add_argument("--base", default="models", help="모델/ckpt 폴더")
    ap.add_argument("--img_dir", default="images", help="DB 아이템 이미지 폴더")
    ap.add_argument("--cnn", default=None, help="CNN pth 경로(미지정시 base/my_fashion_resnet_3.0.pth)")
    ap.add_argument("--ckpt", default=None, help="GNN+CNN DB pt 경로(미지정시 base/gnn_sage_bipartite_with_cnn.pt)")
    ap.add_argument("--cal", default=None, help="calibration.json 경로(미지정시 base/calibration.json)")
    ap.add_argument("--min_score", type=float, default=None, help="(옵션) 이 점수 미만은 제외")
    args = ap.parse_args()

    base = args.base
    CNN_PATH = args.cnn if args.cnn else os.path.join(base, "my_fashion_resnet_3.0.pth")
    CKPT_PT  = args.ckpt if args.ckpt else os.path.join(base, "gnn_sage_bipartite_with_cnn.pt")
    CAL_JSON = args.cal if args.cal else os.path.join(base, "calibration.json")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("🚀 Device:", device)

    # load calibration
    cal = json.load(open(CAL_JSON, "r", encoding="utf-8"))
    T = float(cal["T"]); mass = float(cal["mass"]); max_k = int(cal["max_k"])
    a = float(cal["a"]); b = float(cal["b"])
    print(f"🔧 calibration: T={T}, mass={mass}, max_k={max_k}, a={a:.3f}, b={b:.3f}")

    # load cnn
    cnn = FashionEmbeddingNet(128).to(device)
    cnn.load_state_dict(torch.load(CNN_PATH, map_location=device))
    cnn.eval()

    # load ckpt
    ckpt = torch.load(CKPT_PT, map_location="cpu", weights_only=False)
    item_ids = [str(x) for x in np.asarray(ckpt["item_ids"])]

    Z_cnn = np.asarray(ckpt["item_cnn_emb"], dtype=np.float32)
    Z_gnn = np.asarray(ckpt["item_gnn_emb"], dtype=np.float32) if "item_gnn_emb" in ckpt else np.asarray(ckpt["item_emb"], dtype=np.float32)

    Z_cnn = l2norm_rows(Z_cnn)
    Z_gnn = l2norm_rows(Z_gnn)
    N = Z_cnn.shape[0]
    print("📦 DB items:", N)

    # 1) 새 이미지 -> CNN emb -> 가상 GNN emb
    e_new = embed_image(args.img, cnn, device)
    g_new, k_new = project_to_gnn_auto(e_new, Z_cnn, Z_gnn, max_k=max_k, T=T, mass=mass)
    print(f"🧲 new-image autoK={k_new}")

    # 2) DB 아이템들도 '동일 방식'으로 투영(일관성)
    #    N=1178, max_k=50 -> 보통 수 초 내
    G_db = np.zeros_like(Z_gnn)
    for i in range(N):
        G_db[i], _ = project_to_gnn_auto(Z_cnn[i], Z_cnn, Z_gnn, max_k=max_k, T=T, mass=mass)

    # 3) 점수 계산: raw_cos = cos(g_new, g_db[i]) -> calibrated score
    raw = (G_db @ g_new).astype(np.float32)
    scores = 1.0 / (1.0 + np.exp(-(a * raw + b)))

    # 4) 이미지 존재하는 것만 필터링해서 TOP-K 채우기
    print("\n================ TOP RECOMMENDATIONS ================")
    print("format: rank | item_id | score(0~1) | raw_cos | img_path")

    rank = 0
    for i in np.argsort(-scores):
        iid = item_ids[i]
        img_path = os.path.join(args.img_dir, f"{iid}.jpg")

        # 이미지 파일 없으면 스킵
        if not os.path.exists(img_path):
            continue

        # (옵션) 최소 점수 필터
        if args.min_score is not None and float(scores[i]) < args.min_score:
            continue

        rank += 1
        print(f"{rank:02d} | {iid} | {scores[i]:.4f} | {raw[i]:.4f} | {img_path}")

        if rank >= args.topk:
            break

    if rank < args.topk:
        print(f"⚠️ Warning: only {rank} items found with existing images under current filters.")

if __name__ == "__main__":
    main()
