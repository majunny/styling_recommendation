import torch
import numpy as np
import json
import os

def convert_gnn_data():
    # .pt 파일 경로를 실제 환경에 맞게 수정해야 할 수 있습니다.
    pt_path = "/Users/parkminjun/majun/cloth_GNN/app/src/main/assets/gnn_sage_bipartite_with_cnn.pt"
    
    # 데이터 로드
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)

    # 필요한 데이터 추출
    item_ids = [str(x) for x in np.asarray(ckpt["item_ids"])]
    z_cnn = np.asarray(ckpt["item_cnn_emb"], dtype=np.float32).tolist()
    z_gnn = np.asarray(ckpt["item_gnn_emb"], dtype=np.float32).tolist() if "item_gnn_emb" in ckpt else np.asarray(ckpt["item_emb"], dtype=np.float32).tolist()

    # JSON 형식으로 저장할 딕셔너리 생성
    data_to_save = {
        "item_ids": item_ids,
        "z_cnn": z_cnn,
        "z_gnn": z_gnn
    }

    # JSON 파일로 저장
    output_path = "/Users/parkminjun/majun/cloth_GNN/app/src/main/assets/gnn_data.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_to_save, f, ensure_ascii=False, indent=4)

    print(f"GNN data converted and saved to {output_path}")

if __name__ == "__main__":
    convert_gnn_data()
