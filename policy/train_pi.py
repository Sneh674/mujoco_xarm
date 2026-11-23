
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_grid_utils import NX, NY, MOVES, is_blocked


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 4)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.softmax(x, dim=-1)


EPISODES = 50000
GAMMA = 0.95
LEARNING_RATE = 0.001
MAX_STEPS = NX * NY

device = torch.device("cpu")

policy = PolicyNetwork().to(device)
optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)


def random_cell():
    while True:
        x = np.random.randint(NX)
        y = np.random.randint(NY)

        if not is_blocked(x, y):
            return x, y


def take_step(x, y, action):
    dx, dy = MOVES[action]

    new_x = x + dx
    new_y = y + dy

    if (new_x < 0 or new_x >= NX or
        new_y < 0 or new_y >= NY or
        is_blocked(new_x, new_y)):
        return x, y, True

    return new_x, new_y, False


def get_state(x, y, gx, gy):
    x_diff = gx - x
    y_diff = gy - y

    blocked = []

    for dx, dy in MOVES:
        nx = x + dx
        ny = y + dy

        if (nx < 0 or nx >= NX or
            ny < 0 or ny >= NY or
            is_blocked(nx, ny)):
            blocked.append(1)
        else:
            blocked.append(0)

    return torch.tensor(
        [x_diff, y_diff] + blocked,
        dtype=torch.float32,
        device=device
    )


def get_reward(new_x, new_y, gx, gy, crashed):
    if new_x == gx and new_y == gy:
        return 100, True

    if crashed:
        return -10, False

    return -1, False


def test_policy(n_tests=200):
    policy.eval()

    wins = 0
    crashes = 0

    with torch.no_grad():
        for _ in range(n_tests):
            x, y = random_cell()
            gx, gy = random_cell()

            while (gx, gy) == (x, y):
                gx, gy = random_cell()

            for step in range(MAX_STEPS):
                state = get_state(x, y, gx, gy)

                probs = policy(state)
                action = torch.argmax(probs).item()

                x, y, crashed = take_step(x, y, action)

                if crashed:
                    crashes += 1
                    break

                if (x, y) == (gx, gy):
                    wins += 1
                    break

    policy.train()
    return 100 * wins / n_tests, crashes


def train():
    start_time = time.time()

    log_file = "reinforce_train_info.txt"
    open(log_file, "w").close()
    # Creates the file if it doesn't exist. Clears the file if it already exists.

    for episode in range(1, EPISODES + 1):
        x, y = random_cell()
        gx, gy = random_cell()

        while (gx, gy) == (x, y):
            gx, gy = random_cell()

        log_probs = []
        rewards = []

        for step in range(MAX_STEPS):
            state = get_state(x, y, gx, gy)

            probs = policy(state)

            action = torch.multinomial(probs, 1).item()

            log_prob = torch.log(probs[action])

            new_x, new_y, crashed = take_step(x, y, action)

            reward, done = get_reward(
                new_x, new_y, gx, gy, crashed
            )

            log_probs.append(log_prob)
            rewards.append(reward)

            x, y = new_x, new_y

            if done:
                break

        G = 0
        loss = torch.tensor(0.0, device=device)

        for t in reversed(range(len(rewards))):
            G = rewards[t] + GAMMA * G

            loss = loss - (
                (GAMMA ** t) * G * log_probs[t]
            )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % 1000 == 0:
            win_rate, crashes = test_policy()

            elapsed = time.time() - start_time

            info = (
                f"Episode: {episode}\n"
                f"Loss: {loss.item():.4f}\n"
                f"Win rate: {win_rate:.1f}%\n"
                f"Crashes: {crashes}/200\n"
                f"Time: {elapsed:.2f} seconds\n"
                "---------------------------\n"
            )

            print(info)

            with open(log_file, "a") as f:
                f.write(info)

            torch.save(
                policy.state_dict(),
                "reinforce_checkpoint.pth"
            )

    torch.save(policy.state_dict(), "reinforce_model.pth")
    print("Model saved successfully!")


if __name__ == "__main__":
    try:
        train()
    except KeyboardInterrupt:
        torch.save(
            policy.state_dict(),
            "reinforce_model.pth"
        )
        print("Training interrupted. Model saved.")
