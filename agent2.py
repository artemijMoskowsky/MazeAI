import numpy as np
from typing import List
import random
import json

def convert(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, list):
        return [convert(x) for x in obj]
    else:
        return obj

class NetworkError(Exception):
    def __init__(self, message):
        super().__init__(message)

def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

class Network:
    def __init__(self, layers: List[int], learning_rate=0.01):
        if len(layers) < 2:
            raise NetworkError("Network doesn't have enough layers")
        
        self.weights = [np.random.randn(layers[i], layers[i+1]) * 0.1 for i in range(len(layers)-1)]
        self.buffer = []
        self.learning_rate = learning_rate

    def tangensoid(self, x):
        return np.tanh(x)

    def derivative(self, x):
        return 1 - x ** 2

    # Функція для отримання результату через ваги нейронів
    def forward(self, inputs: List[float]):
        if isinstance(inputs[0], list):
            data = np.array(inputs)
        else:
            data = np.array([inputs])
        self.buffer = [data]
        for w in range(len(self.weights)):
            data = data @ self.weights[w]
            self.buffer.append(data)
            
            # Класичний варіант, для спрощення чисел:
            if w < len(self.weights)-1:
                self.buffer[-1] = self.tangensoid(self.buffer[-1])
        return self.buffer[-1]
    
    # Функція зворотнього поширення помилки
    def backpropagation(self, out: List[float]):
        if isinstance(out[0], list):
            out = np.array(out)
        else:
            out = np.array([out])
        
        # Класичний варіант, для спрощення чисел:
        # delta = (self.buffer[-1] - out) * self.derivative(self.buffer[-1])
        delta = (self.buffer[-1] - out)
        
        for i in reversed(range(len(self.weights))):
            X = self.buffer[i]
            dW = X.T @ delta
            dW = np.clip(dW, -1, 1)
            self.weights[i] -= self.learning_rate * (dW / len(out))
            
            if i > 0:
                delta = (delta @ self.weights[i].T) * self.derivative(self.buffer[i])

    def save_weights(self):
        with open("weights.json", "w", encoding="utf-8") as file:
            weights = convert(self.weights)
            file.write(json.dumps({"weights": weights}, indent=1))


class QAgent(Network):
    def __init__(self, layers: List[int], learning_rate = 0.1, epochs = 400, learning = True):
        super().__init__(layers, learning_rate)
        self.layers = layers

        self.alpha = 0.1
        self.gamma = 0.9

        self.epochs = epochs

        self.greedy_chance = 100

        self.states_memory_buffer = []
        self.rewards_memory_buffer = []

        self.batch_index = 0
        
        self.learning_ = learning

    def add_to_memory(self, state, action, reward, new_state, is_dead = False):

        if state not in self.states_memory_buffer:
            self.states_memory_buffer.append(state)
            self.rewards_memory_buffer.append([0 for i in range(self.layers[-1])])

        index = self.states_memory_buffer.index(state)

        if new_state not in self.states_memory_buffer:
            self.states_memory_buffer.append(new_state)
            if is_dead:
                self.rewards_memory_buffer.append([-5 for i in range(self.layers[-1])])
            else:
                self.rewards_memory_buffer.append([0 for i in range(self.layers[-1])])

        new_index = self.states_memory_buffer.index(new_state)

        self.rewards_memory_buffer[index][action] = (1 - self.alpha) * self.rewards_memory_buffer[index][action] + self.alpha * (reward + self.gamma * max(self.rewards_memory_buffer[new_index]))

    def greedy(self):
        chance = random.randint(0, 10000)
        chance = chance / 100
        if chance <= self.greedy_chance:
            self.greedy_chance *= 0.998
            return random.randint(0, self.layers[-1]-1)
        else:
            return None

    def learning(self):
        if not self.learning_:
            return

        MEM_LEN = len(self.states_memory_buffer)-1
        for e in range(self.epochs):
            memory_indexes = np.random.choice(np.arange(0, MEM_LEN), size=30 if MEM_LEN >= 30 else MEM_LEN, replace=False)
            
            states = []
            answers = []
            for memory_index in memory_indexes:

                zeros = [0 for i in range(self.layers[-1])]
                zeros[np.argmax(self.rewards_memory_buffer[memory_index])] = 1
                states.append(self.states_memory_buffer[memory_index])
                answers.append(zeros)

            if len(states):
                self.forward(states)
                self.backpropagation(answers)

            

    def action(self, inputs: List[float], greedy_: bool = True):
        if greedy_:
            greedy = self.greedy()
            if greedy != None:
                return greedy
        ans = self.forward(inputs)
        act = np.argmax(ans[0])

        return act
    

# LEARNING = [
#     [[0, 0, 1], 0],
#     [[0, 1, 0], 0],
#     [[1, 0, 0], 1],
#     [[0, 1, 1], 0],
#     [[1, 1, 0], 2],
#     [[1, 0, 1], 1]
# ]

# EPOCHS = 10000

# agent = QAgent([3, 6, 6, 3], epochs=10)
# for e in range(EPOCHS):
#     for test in LEARNING:
#         ans = agent.action(test[0])
#         agent.add_to_memory(test[0], ans, 1 if ans == test[1] else -1, test[0])
#     agent.learning()

# print(agent.rewards_memory_buffer)

# for test in LEARNING:
#     print(test[0], agent.action(test[0], greedy_=False))
    
# Тестування нейронної мережі без Q агента
# net = Network([3, 6, 3])

# task_buffer = [
#     [[0, 0, 1], [1, 0, 0]],
#     [[0, 1, 0], [1, 0, 0]],
#     [[1, 0, 0], [0, 1, 0]],
#     [[0, 1, 1], [1, 0, 0]],
#     [[1, 1, 0], [0, 0, 1]],
#     [[1, 0, 1], [0, 1, 0]]
# ]

# epochs = 100000

# for e in range(epochs//100):
#     for task, answer in task_buffer:
#         net.forward(task)
#         net.backpropagation(answer)

# print(np.argmax(net.forward([0, 0, 1]))+1)
# print(np.argmax(net.forward([0, 1, 0]))+1)
# print(np.argmax(net.forward([1, 0, 0]))+1)
# print(np.argmax(net.forward([0, 1, 1]))+1)
# print(np.argmax(net.forward([1, 1, 0]))+1)
# print(np.argmax(net.forward([1, 0, 1]))+1)

# task_buffer = [
#     [[0, 0, 1], [1, 0, 0]],
#     [[0, 1, 0], [1, 0, 0]],
#     [[1, 0, 0], [0, 1, 0]],
#     [[0, 1, 1], [1, 0, 0]],
#     [[1, 1, 0], [0, 0, 1]],
#     [[1, 0, 1], [0, 1, 0]]
# ]

# print("-------------------------")

# for e in range(epochs):
#     random_task = random.choice(task_buffer)
#     net.forward(random_task[0])
#     net.backpropagation(random_task[1])


# print(np.argmax(net.forward([0, 0, 1]))+1)
# print(np.argmax(net.forward([0, 1, 0]))+1)
# print(np.argmax(net.forward([1, 0, 0]))+1)
# print(np.argmax(net.forward([0, 1, 1]))+1)
# print(np.argmax(net.forward([1, 1, 0]))+1)
# print(np.argmax(net.forward([1, 0, 1]))+1)

# print(net.forward([0, 0, 1]))
# print(net.forward([0, 1, 0]))
# print(net.forward([1, 0, 0]))
# print(net.forward([0, 1, 1]))
# print(net.forward([1, 1, 0]))
# print(net.forward([1, 0, 1]))

# net.save_weights()