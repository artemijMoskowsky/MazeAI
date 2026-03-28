import pygame
import numpy as np
from maze_creator import *
from game_classes import *
# from network import *
from agent2 import *
import copy

pygame.init()

# Розміри вікна
SIZE = 400, 400
# Створення вікна
window = pygame.display.set_mode(SIZE)
pygame.display.set_caption("Maze AI")

# Генерація матриці з зображення
_map = create_map("map2.png")
# Вирахування 1 блоку
STEP = SIZE[0] / len(_map)
# Кадри в секунду
FPS = 60

# Створення гравця
player = Player(0,0,STEP,STEP)

agent = QAgent([25, 250, 72, 4], 0.0005, 400)
# Завантаження ваг
# with open("weights.json", "r") as file:
#     data = json.loads(file.read())["weights"]
#     print(data)
#     agent.weights = data

# Генерація порожньої матриці
maze_map = [[0 for i in range(20)] for j in range(20)]
# Створення списку, для подальшого відображення стін
walls = []
# Створення квадрату для відображення фінішу
finish = pygame.Rect(0,0,STEP,STEP)
vision_rect = pygame.Rect((player.x-player.vision_radius)*STEP, (player.y-player.vision_radius)*STEP, (player.vision_radius*2+1)*STEP, (player.vision_radius*2+1)*STEP)

spawn = [0, 0]

def get_distance(x1, y1, x2, y2):
    return abs(x1 - x2) + abs(y1 - y2)

# Заповнення матриці
for idy, row in enumerate(_map):
    for idx, column in enumerate(row):
        # Якщо піксель білий - відмічаємо стіну на матриці позначкою "-1"
        if np.array_equal(column, [255, 255, 255]):
            walls.append(pygame.Rect(idx * STEP, idy * STEP, STEP, STEP))
            maze_map[idy][idx] = -1
        # Якщо піксель синій - це старт для граця
        elif np.array_equal(column, [255, 41, 0]):
            player.x = idx
            player.y = idy
            spawn = [idx, idy]
        # Якщо піксель зелений - це фініш, відмічаємо на матриці позначкою "1"
        elif np.array_equal(column, [0, 255, 51]):
            finish.x = idx * STEP
            finish.y = idy * STEP
            maze_map[idy][idx] = 1

maze_map_backup = copy.deepcopy(maze_map)

game_running = True

clock = pygame.time.Clock()

reward = 0

greedy_font = pygame.font.Font(None, 15)
learning_font = pygame.font.Font(None, 15)

learning_chance = 0.3

while game_running:
    clock.tick(FPS)
    window.fill((0,0,0))
    direction = None
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            game_running = False
            agent.save_weights()
            break
        # Ручне керування
        # elif event.type == pygame.KEYUP:
        #     if event.key == pygame.K_a:
        #         direction = 0
        #     elif event.key == pygame.K_w:
        #         direction = 1
        #     elif event.key == pygame.K_d:
        #         direction = 2
        #     elif event.key == pygame.K_s:
        #         direction = 3
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_UP:
                FPS = 120
            if event.key == pygame.K_DOWN:
                FPS = 10
            if event.key == pygame.K_e:
                print(player.get_vision(maze_map))

    if maze_map[player.y][player.x] == 1:
        game_running = False
        agent.save_weights()
        reward = 10

    reward = 0

    state = player.get_vision(maze_map)

    action = agent.action(state)

    player.move(maze_map, action)

    new_state = player.get_vision(maze_map)

    player.render(window)

    if maze_map[player.y][player.x] == -0.5:
        reward += -0.5
    else:
        reward += 0.3
    if player.is_dead:
        reward += -10
        player.x, player.y = spawn
        maze_map = copy.deepcopy(maze_map_backup)
        player.is_dead = False
        agent.add_to_memory(state, action, reward, new_state, True)
    else:
        agent.add_to_memory(state, action, reward, new_state)
    
    if random.randint(0, 10000) /100 < learning_chance:
        agent.learning()
    elif learning_chance < 3:
        learning_chance *= 1.0005
    vision_rect.x = (player.x-player.vision_radius)*STEP
    vision_rect.y = (player.y-player.vision_radius)*STEP

    player.get_vision(maze_map)

    for wall in walls:
        pygame.draw.rect(window, (255,255,255), wall)

    pygame.draw.rect(window, (0,255,51), finish)

    pygame.draw.rect(window, (255, 0, 0), vision_rect, 2)

    greedy_text = greedy_font.render(str(agent.greedy_chance), True, (255, 0, 0))
    learning_text = learning_font.render(str(learning_chance), True, (0, 255, 0))
    window.blit(greedy_text, (0,0))
    window.blit(learning_text, (0, 15))
    pygame.display.flip()