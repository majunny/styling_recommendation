import torch
import torch.nn as nn
from torchvision import models

# recommend.py에 정의된 모델과 동일한 구조
class FashionEmbeddingNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, emb)
    def forward(self, x):
        return self.backbone(x)

def convert():
    # 모델 인스턴스 생성
    model = FashionEmbeddingNet(128)

    # .pth 가중치 파일 로드
    # pth 파일 경로를 실제 환경에 맞게 수정해야 할 수 있습니다.
    pth_path = "/Users/parkminjun/majun/cloth_GNN/app/src/main/assets/my_fashion_resnet_3.0.pth"
    model.load_state_dict(torch.load(pth_path, map_location=torch.device('cpu')))

    # 모델을 평가 모드로 설정
    model.eval()

    # TorchScript로 변환
    scripted_model = torch.jit.script(model)

    # 변환된 모델 저장
    # 저장 경로를 실제 환경에 맞게 수정해야 할 수 있습니다.
    output_path = "/Users/parkminjun/majun/cloth_GNN/app/src/main/assets/my_fashion_resnet_3.0.pt"
    scripted_model.save(output_path)

    print(f"Model converted and saved to {output_path}")

if __name__ == "__main__":
    convert()
