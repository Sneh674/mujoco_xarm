"""Grid-only evaluation using the same geometry rule as grid_utils.py."""
import xml.etree.ElementTree as ET
from collections import deque
import random

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]

class Grid:
    def __init__(self, scene, cell=0.05, margin=0.01):
        geoms = ET.parse(scene).getroot().findall('./worldbody/geom')
        board = next(g for g in geoms if g.get('name') == 'board')
        bx, by, _ = map(float, board.get('pos').split())
        hx, hy, _ = map(float, board.get('size').split())
        self.NX, self.NY = int(2*hx/cell), int(2*hy/cell)
        w, h = 2*hx/self.NX, 2*hy/self.NY
        self.blocked = set()
        for g in geoms:
            if not g.get('name', '').startswith('obstacle'):
                continue
            ox, oy, _ = map(float, g.get('pos').split())
            sx, sy, _ = map(float, g.get('size').split())
            for x in range(self.NX):
                for y in range(self.NY):
                    cx, cy = bx-hx+(x+.5)*w, by-hy+(y+.5)*h
                    if abs(cx-ox) < sx+w/2+margin and abs(cy-oy) < sy+h/2+margin:
                        self.blocked.add((x,y))
        self.free = [(x,y) for x in range(self.NX) for y in range(self.NY) if not self.is_blocked(x,y)]

    def is_blocked(self,x,y):
        return not (0 <= x < self.NX and 0 <= y < self.NY) or (x,y) in self.blocked

    def features(self, start, goal):
        x,y = start
        return [goal[0]-x, goal[1]-y] + [int(self.is_blocked(x+dx,y+dy)) for dx,dy in MOVES]

    def distances(self,start):
        dist = {start:0}
        queue = deque([start])
        while queue:
            x,y = queue.popleft()
            for dx,dy in MOVES:
                p = (x+dx,y+dy)
                if p not in dist and not self.is_blocked(*p):
                    dist[p] = dist[x,y]+1
                    queue.append(p)
        return dist

    def pairs(self,n,seed):
        candidates = [(s,g,d) for s in self.free for g,d in sorted(self.distances(s).items()) if s != g]
        return random.Random(seed).sample(candidates,n)
