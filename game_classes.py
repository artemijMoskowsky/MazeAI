import pygame

class Player(pygame.Rect):
    def __init__(self, x, y, width, height, step = 20):
        super().__init__(x, y, width, height)
        self.step = step
        self.is_dead = False
        self.vision_radius = 2

    def move(self, maze_map, direction):
        if direction != None:
            if direction == 0:
                if maze_map[self.y][self.x-1] != -1:
                    maze_map[self.y][self.x] = -0.5
                    self.x -= 1
                else:
                    self.is_dead = True
            elif direction == 1:
                if maze_map[self.y-1][self.x] != -1:
                    maze_map[self.y][self.x] = -0.5
                    self.y -= 1
                else:
                    self.is_dead = True
            elif direction == 2:
                if maze_map[self.y][self.x+1] != -1:
                    maze_map[self.y][self.x] = -0.5
                    self.x += 1
                else:
                    self.is_dead = True
            elif direction == 3:
                if maze_map[self.y+1][self.x] != -1:
                    maze_map[self.y][self.x] = -0.5
                    self.y += 1
                else:
                    self.is_dead = True

    @staticmethod
    def void_checker(x, y, size):
        if x < 0 or y < 0 or x > size or y > size:
            return False
        else:
            return True

    def get_vision(self, maze_map):
        size = len(maze_map)-1
        vision_matrix = [[maze_map[y][x] if self.void_checker(x, y, size) else -1 for x in range(self.x-self.vision_radius, self.x+self.vision_radius+1)]
                          for y in range(self.y-self.vision_radius, self.y+self.vision_radius+1)]
        vision_list = []
        for row in vision_matrix:
            vision_list.extend(row)
        return vision_list

    def render(self, window):
        color = (0,0,255)
        if self.is_dead:
            color = (255,0,0)
        pygame.draw.rect(window, color, pygame.Rect(self.x*self.step, self.y*self.step, self.width, self.height))