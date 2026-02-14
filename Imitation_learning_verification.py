import numpy as np
import torch
import torch.nn as nn
import heapq

# ==========================
# 基本設定
# ==========================
GRID_SIZE = 16
GOAL = (5,5)

FORWARD=0
LEFT=1
RIGHT=2
STOP=3

UP=0
RIGHT_DIR=1
DOWN=2
LEFT_DIR=3

DIR_VEC = {
    UP:(-1,0),
    RIGHT_DIR:(0,1),
    DOWN:(1,0),
    LEFT_DIR:(0,-1)
}

# ==========================
# A*
# ==========================
def astar(grid,start,goal):
    h=lambda a,b:abs(a[0]-b[0])+abs(a[1]-b[1])
    open_set=[]
    heapq.heappush(open_set,(0,start))
    came={}
    g={start:0}

    while open_set:
        _,cur=heapq.heappop(open_set)

        if cur==goal:
            path=[]
            while cur in came:
                path.append(cur)
                cur=came[cur]
            return path[::-1]

        for d in DIR_VEC.values():
            nxt=(cur[0]+d[0],cur[1]+d[1])

            if 0<=nxt[0]<GRID_SIZE and 0<=nxt[1]<GRID_SIZE:
                if grid[nxt]==1:
                    continue

                newg=g[cur]+1
                if nxt not in g or newg<g[nxt]:
                    g[nxt]=newg
                    f=newg+h(nxt,goal)
                    heapq.heappush(open_set,(f,nxt))
                    came[nxt]=cur
    return None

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
model.load_state_dict(torch.load("cnn_5x5_model_v2.pth"))
model.eval()

# ==========================
# 人配置（テスト用）
# ==========================
human_positions=[(0,3),(1,3),(2,3)]

# ==========================
# 5×5取得
# ==========================
def get_5x5(pos,dir):
    grid=np.zeros((5,5))
    for hx,hy in human_positions:
        dx=hx-pos[0]
        dy=hy-pos[1]

        if dir==UP:
            rx,ry=-dx,-dy
        elif dir==RIGHT_DIR:
            rx,ry=-dy,dx
        elif dir==DOWN:
            rx,ry=dx,dy
        else:
            rx,ry=dy,-dx

        gx=2+rx
        gy=2+ry
        if 0<=gx<5 and 0<=gy<5:
            grid[gx,gy]=1
    return grid

# ==========================
# 実行
# ==========================
agent_pos=(0,0)
agent_dir=RIGHT_DIR

static_grid=np.zeros((GRID_SIZE,GRID_SIZE))

print("=== 動的マップ統合 SLAM開始 ===")

for step in range(60):

    if agent_pos==GOAL:
        print("🎉 GOAL到達！")
        break

    # ===== 動的マップ作成 =====
    dynamic_grid = static_grid.copy()
    for hx,hy in human_positions:
        dynamic_grid[hx,hy] = 1

    # ===== A*再計算 =====
    path=astar(dynamic_grid,agent_pos,GOAL)

    if path is None or len(path)==0:
        print("経路なし")
        break

    next_cell=path[0]
    dy=next_cell[0]-agent_pos[0]
    dx=next_cell[1]-agent_pos[1]

    desired_dir=None
    for k,v in DIR_VEC.items():
        if v==(dy,dx):
            desired_dir=k

    if desired_dir==agent_dir:
        astar_dir=FORWARD
    else:
        diff=(desired_dir-agent_dir)%4
        astar_dir=RIGHT if diff==1 else LEFT

    # ===== CNN判断 =====
    local_map=get_5x5(agent_pos,agent_dir)
    x=torch.tensor(local_map,dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    astar_tensor=torch.tensor([[astar_dir]],dtype=torch.float32)

    with torch.no_grad():
        out=model(x,astar_tensor)
        action=torch.argmax(out,dim=1).item()

    # ===== 行動適用 =====
    if action==FORWARD:
        move=DIR_VEC[agent_dir]
        agent_pos=(agent_pos[0]+move[0],agent_pos[1]+move[1])
    elif action==LEFT:
        agent_dir=(agent_dir-1)%4
    elif action==RIGHT:
        agent_dir=(agent_dir+1)%4
    elif action==STOP:
        print("STOP選択")
        break

    print(f"Step {step:3} | Pos:{agent_pos} Dir:{agent_dir} | Action:{action}")

print("終了")