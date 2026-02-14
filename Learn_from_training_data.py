import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pickle

# ==========================
# データ読み込み（v2）
# ==========================
with open("cnn_5x5_dataset_v2.pkl","rb") as f:
    raw_data = pickle.load(f)

print("📦 データ数:",len(raw_data))

# ==========================
# Dataset定義
# ==========================
class CNNDataset(Dataset):
    def __init__(self,data):
        self.data=data

    def __len__(self):
        return len(self.data)

    def __getitem__(self,idx):
        local_map, astar_dir, label = self.data[idx]

        x = torch.tensor(local_map,dtype=torch.float32).unsqueeze(0)
        astar = torch.tensor([astar_dir],dtype=torch.float32)
        y = torch.tensor(label,dtype=torch.long)

        return x, astar, y

dataset = CNNDataset(raw_data)
loader = DataLoader(dataset,batch_size=64,shuffle=True)

# ==========================
# CNNモデル
# ==========================
class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(32*5*5 + 1,64),
            nn.ReLU(),
            nn.Linear(64,4)
        )

    def forward(self,x,astar_dir):
        x = self.conv(x)
        x = x.view(x.size(0),-1)
        x = torch.cat([x,astar_dir],dim=1)
        return self.fc(x)

model = CNNModel()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=0.001)

# ==========================
# 学習
# ==========================
EPOCHS = 12

print("🚀 改良教師v2 学習開始")

for epoch in range(EPOCHS):

    total_loss=0
    correct=0
    total=0

    for x,astar,y in loader:

        optimizer.zero_grad()

        out = model(x,astar)
        loss = criterion(out,y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _,pred = torch.max(out,1)
        correct += (pred==y).sum().item()
        total += y.size(0)

    acc = correct/total*100
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss:{total_loss:.3f} | Acc:{acc:.2f}%")

# ==========================
# 保存
# ==========================
torch.save(model.state_dict(),"cnn_5x5_model_v2.pth")

print("✅ 学習完了 & 保存: cnn_5x5_model_v2.pth")