# test_only. py
import torch
from torch. utils.data import DataLoader
from Dataset_shaspec import MultimodalDatasetShaSpec
from models_shaspec import ShaSpecFusionModel
from train_shaspec import test_missing_modalities

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型
model = ShaSpecFusionModel(num_classes=6, shared_dim=256, specific_dim=256).to(device)
checkpoint = torch.load(r"E:\1_A_dataset\a_methods\ShaSpec\experiments\shaspec_20251225_001857\best_model.pth")  # 改为您的实验路径
model.load_state_dict(checkpoint['model_state_dict'])

# 加载测试集
test_dataset = MultimodalDatasetShaSpec(
    base_dir=r"E:\1_A_dataset\dataset_v1",
    split="test",
    modality_dropout=False
)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

# 测试
results = test_missing_modalities(model, test_loader, device)
print("\n最终结果：", results)