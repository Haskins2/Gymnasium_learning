import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from agent import BlackjackAgent


def get_moving_avgs(arr, window, convolution_mode):
    """Compute moving average to smooth noisy data."""
    return np.convolve(
        np.array(arr).flatten(),
        np.ones(window),
        mode=convolution_mode
    ) / window


def plot_training_results(env, agent, rolling_length=500):
    """Plot training results including rewards, episode lengths, and training error."""
    fig, axs = plt.subplots(ncols=3, figsize=(12, 5))

    # Episode rewards (win/loss performance)
    axs[0].set_title("Episode rewards")
    reward_moving_average = get_moving_avgs(
        env.return_queue,
        rolling_length,
        "valid"
    )
    axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
    axs[0].set_ylabel("Average Reward")
    axs[0].set_xlabel("Episode")

    # Episode lengths (how many actions per hand)
    axs[1].set_title("Episode lengths")
    length_moving_average = get_moving_avgs(
        env.length_queue,
        rolling_length,
        "valid"
    )
    axs[1].plot(range(len(length_moving_average)), length_moving_average)
    axs[1].set_ylabel("Average Episode Length")
    axs[1].set_xlabel("Episode")

    # Training error (how much we're still learning)
    axs[2].set_title("Training Error")
    training_error_moving_average = get_moving_avgs(
        agent.training_error,
        rolling_length,
        "same"
    )
    axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
    axs[2].set_ylabel("Temporal Difference Error")
    axs[2].set_xlabel("Step")

    plt.tight_layout()
    plt.show()


def test_agent(agent, env, num_episodes=1000):
    """Test agent performance without learning or exploration."""
    total_rewards = []

    # Temporarily disable exploration for testing
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Pure exploitation

    for _ in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    # Restore original epsilon
    agent.epsilon = old_epsilon

    win_rate = np.mean(np.array(total_rewards) > 0)
    average_reward = np.mean(total_rewards)

    print(f"Test Results over {num_episodes} episodes:")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Average Reward: {average_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")


def visualize_q_values(agent):
    """Visualize the Q-value matrix as a heatmap."""
    # Convert defaultdict to a structured format for visualization
    # Blackjack states: (player_sum, dealer_card, usable_ace)
    # We'll create a 2D matrix for player_sum vs dealer_card, averaged over usable_ace
    
    # Get all unique states
    states = list(agent.q_values.keys())
    
    if not states:
        print("No Q-values to visualize")
        return
    
    # Extract ranges - limit to valid Blackjack ranges
    all_player_sums = sorted(set(state[0] for state in states))
    all_dealer_cards = sorted(set(state[1] for state in states))
    
    # Filter to valid Blackjack ranges
    player_sums = [s for s in all_player_sums if 4 <= s <= 21]  # Valid player sums in Blackjack
    dealer_cards = [c for c in all_dealer_cards if 1 <= c <= 10]  # Valid dealer cards
    
    # Create matrices for each action (hit=0, stand=1)
    q_hit_matrix = np.full((len(player_sums), len(dealer_cards)), np.nan)
    q_stand_matrix = np.full((len(player_sums), len(dealer_cards)), np.nan)
    
    # Fill matrices with Q-values (average over usable_ace)
    for i, player_sum in enumerate(player_sums):
        for j, dealer_card in enumerate(dealer_cards):
            # Average Q-values over usable_ace (True/False)
            hit_values = []
            stand_values = []
            
            for usable_ace in [True, False]:
                state = (player_sum, dealer_card, usable_ace)
                if state in agent.q_values:
                    stand_values.append(agent.q_values[state][0])  # stand action (0)
                    hit_values.append(agent.q_values[state][1])   # hit action (1)
            
            if hit_values:
                q_hit_matrix[i, j] = np.mean(hit_values)
            if stand_values:
                q_stand_matrix[i, j] = np.mean(stand_values)
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Hit action heatmap
    im1 = ax1.imshow(q_hit_matrix, cmap='RdYlBu_r', aspect='auto')
    ax1.set_title('Q-values for HIT action')
    ax1.set_xlabel('Dealer Card')
    ax1.set_ylabel('Player Sum')
    ax1.set_xticks(range(len(dealer_cards)))
    ax1.set_xticklabels(dealer_cards)
    ax1.set_yticks(range(len(player_sums)))
    ax1.set_yticklabels(player_sums)
    plt.colorbar(im1, ax=ax1, label='Q-value')
    
    # Stand action heatmap
    im2 = ax2.imshow(q_stand_matrix, cmap='RdYlBu_r', aspect='auto')
    ax2.set_title('Q-values for STAND action')
    ax2.set_xlabel('Dealer Card')
    ax2.set_ylabel('Player Sum')
    ax2.set_xticks(range(len(dealer_cards)))
    ax2.set_xticklabels(dealer_cards)
    ax2.set_yticks(range(len(player_sums)))
    ax2.set_yticklabels(player_sums)
    plt.colorbar(im2, ax=ax2, label='Q-value')
    
    plt.tight_layout()
    plt.show()
    
    # Print some statistics
    print(f"\nQ-value Matrix Statistics:")
    print(f"Total states explored: {len(states)}")
    print(f"Player sum range: {min(player_sums)} - {max(player_sums)}")
    print(f"Dealer card range: {min(dealer_cards)} - {max(dealer_cards)}")
    print(f"Hit Q-values range: {np.nanmin(q_hit_matrix):.3f} to {np.nanmax(q_hit_matrix):.3f}")
    print(f"Stand Q-values range: {np.nanmin(q_stand_matrix):.3f} to {np.nanmax(q_stand_matrix):.3f}")


