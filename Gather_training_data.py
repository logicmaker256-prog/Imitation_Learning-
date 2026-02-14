import numpy as np
import heapq
import random
import pickle

GRID_SIZE = 16
GOAL = (5,5)
DATA_SIZE = 30000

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
                if grid[nxt]==1: continue
                newg=g[cur]+1
                if nxt not in g or newg<g[nxt]:
                    g[nxt]=newg
                    f=newg+h(nxt,goal)
                    heapq.heappush(open_set,(f,nxt))
                    came[nxt]=cur
    return None

def get_5x5(pos,dir,human_positions):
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

# ===== 改良教師 =====
def improved_logic(local_map, astar_dir):
    front = local_map[1,2]
    right_front = local_map[2,3]
    left_front = local_map[2,1]

    if front == 1:
        if right_front == 0:
            return RIGHT
        elif left_front == 0:
            return LEFT
        else:
            return STOP
    return astar_dir

data=[]
static_grid=np.zeros((GRID_SIZE,GRID_SIZE))

print("=== 改良教師データ生成開始 ===")

while len(data) < DATA_SIZE:

    agent_pos=(random.randint(0,15),random.randint(0,15))
    agent_dir=random.randint(0,3)

    if agent_pos==GOAL:
        continue

    # 人を複数ランダム配置
    human_positions=[]
    for _ in range(random.randint(1,3)):
        human_positions.append((random.randint(0,15),random.randint(0,15)))

    path=astar(static_grid,agent_pos,GOAL)
    if path is None or len(path)==0:
        continue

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

    local_map=get_5x5(agent_pos,agent_dir,human_positions)

    final_action=improved_logic(local_map,astar_dir)

    data.append((local_map, astar_dir, final_action))

    if len(data)%5000==0:
        print("生成:",len(data))

print("完了:",len(data))

with open("cnn_5x5_dataset_v2.pkl","wb") as f:
    pickle.dump(data,f)

print("保存完了: cnn_5x5_dataset_v2.pkl")