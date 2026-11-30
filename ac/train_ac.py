import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return torch.softmax(self.fc3(x), dim=-1)


class CriticNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


if __name__ == '__main__':
    from train_grid_utils import NX, NY, MOVES, BLOCKED, is_blocked

    start_time = time.time()
    file_path = 'actor_critic_train_info.txt'
    open(file_path, 'w').close()
    actor = ActorNN()
    critic = CriticNN()
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.001)
    EPISODES = 50000
    GAMMA = 0.95
    MAX_STEPS = NX * NY

    def random_cell():
        while True:
            x = np.random.randint(NX)
            y = np.random.randint(NY)

            if not is_blocked(x, y):
                return x, y
        # return np.random.randint(NX), np.random.randint(NY)


    def take_step(x, y, action):
        """Move one cell. Returns (new x, new y, crashed).
        Moving into an obstacle or off the board is a crash (position stays the same)."""
        new_x = x + MOVES[action][0]
        new_y = y + MOVES[action][1]
        if is_blocked(new_x, new_y):
            return x, y, True
        return new_x, new_y, False
    def get_state(x, y, gx, gy):
        x_diff = gx - x
        y_diff = gy - y

        blocked = []

        for dx, dy in MOVES:
            nx = x + dx
            ny = y + dy

            if nx < 0 or nx >= NX or ny < 0 or ny >= NY:
                blocked.append(1)
            elif is_blocked(nx, ny):
                blocked.append(1)
            else:
                blocked.append(0)

        return torch.tensor(
            # [x, y, x_diff, y_diff] + blocked,
            [x_diff, y_diff] + blocked,
            dtype=torch.float32
        )


    @torch.no_grad()
    def test_policy(n_tests=200):
        wins = 0
        num_crashed = 0
        for _ in range(n_tests):
            x, y = random_cell()
            gx, gy = random_cell()
            while (x, y) == (gx, gy):
                gx, gy = random_cell()
            for step in range(MAX_STEPS):
                probs = actor(get_state(x, y, gx, gy))
                action = torch.argmax(probs).item()
                x, y, crashed = take_step(x, y, action)
                if crashed:
                    num_crashed += 1
                    break
                if (x, y) == (gx, gy):
                    wins += 1
                    break
        return 100.0 * wins / n_tests, num_crashed, n_tests

    episode = 0
    total_actor_loss = 0.0
    total_critic_loss = 0.0
    count = 0
    try:
        for episode in range(1, EPISODES + 1):
            if episode % 50 == 0:
                print('episode:', episode)
            x, y = random_cell()
            gx, gy = random_cell()
            while (x, y) == (gx, gy):
                gx, gy = random_cell()

            for step in range(MAX_STEPS):
                state = get_state(x, y, gx, gy)
                probs = actor(state)
                value = critic(state)
                dist = Categorical(probs)
                action = dist.sample()
                new_x, new_y, crashed = take_step(x, y, action.item())
                next_state = get_state(new_x, new_y, gx, gy)

                done = (new_x, new_y) == (gx, gy)
                reward = 100 if done else (-10 if crashed else -1)

                # One-step TD error (delta), with zero terminal value.
                with torch.no_grad():
                    target = torch.tensor(float(reward))
                    if not done:
                        target = target + GAMMA * critic(next_state)

                delta = target - value
                actor_loss = -dist.log_prob(action) * delta.detach()
                critic_loss = 0.5 * delta.square()

                # Update critic weights w.
                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()

                # Update actor weights theta using the same TD error.
                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                count += 1

                x, y = new_x, new_y
                if done:
                    break

            if episode % 1000 == 0:
                actor.eval()
                win_per, num_crashed, n_tests = test_policy()
                actor.train()
                elapsed_time = time.time() - start_time
                message = (
                    f'episode {episode}: reaches the goal in {win_per:.0f}% of random tests\n'
                    f'crashed {num_crashed} out of {n_tests} tests\n'
                    f'actor loss = {actor_loss.item():.4f}\n'
                    f'critic loss = {critic_loss.item():.4f}\n'
                    f'average actor loss = {total_actor_loss / count:.4f}\n'
                    f'average critic loss = {total_critic_loss / count:.4f}\n'
                    f'Time elapsed: {elapsed_time:.2f} seconds\n'
                )
                print(message)
                with open(file_path, 'a') as f:
                    f.write(message + '\n')
                torch.save(actor.state_dict(), 'actor_checkpoint.pth')
                torch.save(critic.state_dict(), 'critic_checkpoint.pth')
    except KeyboardInterrupt:
        print(f'Training interrupted at episode {episode}')
    finally:
        torch.save(actor.state_dict(), 'actor_model.pth')
        torch.save(critic.state_dict(), 'critic_model.pth')
        print(f'Model saved. Time elapsed: {time.time() - start_time:.2f} seconds')
