
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def get_spin_result(win_prob):
    """
    Given a win probability between 0 and 1, the function returns whether the probability will result in a win.

    :param win_prob: The probability of winning
    :type win_prob: float
    :return: The result of the spin.
    :rtype: bool
    """
    result = False
    if np.random.random() <= win_prob:
        result = True
    return result

def simulate_episodes(win_prob, num_episodes):
    """
    Given a win probability between 0 and 1, and a number of episodes to simulate, the
    function returns the result of each spin per episode of 1000 spins.

    :param win_prob: The probability of winning
    :param: num_episodes: Number of episodes to simulate
    :type win_prob: float
    :type num_episodes: int
    :return: The result of each spin per episode of 1000 spins.
    :rtype: ndarray
    """
    tracking_all = np.empty([num_episodes, 1000], dtype=int)  # set up ndarray with rows == num_episodes, cols == 1000
    for i in range(num_episodes):
        episode_winnings = 0  # for each episode, set the winnings back to 0
        tracked_amount = np.array([])  # store episode_winnings as it changes
        while episode_winnings < 80 and len(tracked_amount) < 1000:  # if we haven't hit max winnings (80) and we haven't hit 1000 spins, keep betting
            won = False
            bet_amount = 1  #minimum bet
            while not won and len(tracked_amount) < 1000:  # keep betting until we win or hit 1000 spins.
                won = get_spin_result(win_prob)  # get the spin res
                if won == True:
                    episode_winnings += bet_amount  # add winnings on win
                else:
                    episode_winnings -= bet_amount  # subtract bet on loss
                    bet_amount = bet_amount * 2  # if we lose, double it
                tracked_amount = np.append(tracked_amount, np.array([episode_winnings]))  # track the winnings after each spin
        if episode_winnings >= 80 and len(tracked_amount) < 1000:  # if we hit max winnings without meeting 1000 spins, fill with episode_winnings
            incomplete = 1000 - len(tracked_amount)
            tracked_amount = np.append(tracked_amount, np.full((1, incomplete), episode_winnings))
        tracking_all[i] = tracked_amount  # replace row of tracking_all with current episode spin data
    return tracking_all

def generate_10sim_plot():
    """
    This function will run 10 simulations and plot the episode_winnings for every spin in each simulation.
    """
    win_prob = 18/38  # 18 black, 18 red, 2 green == 38
    sim_out = simulate_episodes(win_prob, 10)
    with open('p1_results.txt', 'w') as f:
        f.write('results for 10 simulations:\n')
        f.write(f'\n{sim_out}\n')
    for sim in sim_out:
        plt.plot(sim)
    plt.legend(['Run 1', 'Run 2', 'Run 3', 'Run 4', 'Run 5', 'Run 6', 'Run 7', 'Run 8', 'Run 9', 'Run 10'])
    plt.title('10 Episodes of 1000 Spins')
    plt.xlabel('Run Number')
    plt.ylabel('Episode Winnings ($)')
    plt.xlim([0, 300])
    plt.ylim([-256, 100])
    plt.savefig('images/10_successive_episodes.png')
    plt.close()

def generate_1000sim_mean_plot():
    """
    This function will run 1000 simulations and plot the mean episode_winnings for every spin in each simulation.
    """
    win_prob = 18/38
    sim_out = simulate_episodes(win_prob, 1000)
    col_means = np.mean(sim_out, axis=0)
    col_stds = np.std(sim_out, axis=0)
    plus_std = col_means + col_stds
    minus_std = col_means - col_stds
    with open('p1_results.txt', 'a') as f:
        f.write('results for 1000 simulations:\n')
        f.write(f'\n{sim_out}\n')
        f.write(f'means: {col_means}\n')
        f.write(f'standard deviations: {col_stds}\n')
    plt.figure()
    plt.plot(col_means)
    plt.plot(plus_std)
    plt.plot(minus_std)
    plt.legend(['mean', 'mean + (std)', 'mean - (std)'])
    plt.title('Average Winnings at each Spin Number')
    plt.xlabel('Spin Number')
    plt.ylabel('Average Winnings')
    plt.xlim([0, 300])
    plt.ylim([-256, 100])
    plt.savefig('images/1000_successive_episodes_mean.png')
    plt.close()

def generate_1000sim_median_plot():
    """
    This function will also run 1000 simulations, and plot the median episode_winnings for every spin in each simulation.
    """
    win_prob = 18/38
    sim_out = simulate_episodes(win_prob, 1000)
    col_median = np.median(sim_out, axis=0)
    col_stds = np.std(sim_out, axis=0)
    plus_std = col_median + col_stds
    minus_std = col_median - col_stds
    with open('p1_results.txt', 'a') as f:
        f.write(f'medians: {col_median}\n')
    plt.figure()
    plt.plot(col_median)
    plt.plot(plus_std)
    plt.plot(minus_std)
    plt.legend(['median', 'median + (std)', 'median - (std)'])
    plt.title('Median Winnings at each Spin Number')
    plt.xlabel('Spin Number')
    plt.ylabel('Median Winnings')
    plt.xlim([0, 300])
    plt.ylim([-256, 100])
    plt.savefig('images/1000_successive_episodes_median.png')
    plt.close()

def simulate_episodes_with_limit(win_prob, num_episodes):
    """
    Given a win probability between 0 and 1, and a number of episodes to simulate, the
    function returns the result of each spin per episode of 1000 spins.

    This function will include a betting limit of -256, when the player reaches this limit, they will run out of
    money to bet.

    :param win_prob: The probability of winning
    :param: num_episodes: Number of episodes to simulate
    :type win_prob: float
    :type num_episodes: int
    :return: The result of each spin per episode of 1000 spins.
    :rtype: ndarray
    """
    tracking_all = np.empty([num_episodes, 1000], dtype=int)  # ndarray, rows is num_eps. 1000 columns, one for each spin.
    for i in range(num_episodes):  # loop through the num_episodes, each loop == 1 simulation
        episode_winnings = 0  # winnings starts at 0
        minimum_amount = -256  # lowest amount the wallet can go is -256, stored as minimum_amount
        tracked_amount = np.array([])  # variable store tracking for current ep

        while minimum_amount < episode_winnings < 80 and len(tracked_amount) < 1000:  # while we are above -256, and below 80, and haven't done 1000 spins
            won = False
            bet_amount = 1  # start with $1 bets
            while not won and len(tracked_amount) < 1000:  # While we have not won and have not hit 1000 spins, continue spinning
                won = get_spin_result(win_prob)  # Get result
                if won == True:
                    episode_winnings += bet_amount  # if we win, add the bet winnings to the total episode winnings
                else:
                    episode_winnings -= bet_amount  # if we lose, deduct the bet winnings from the total episode winnings
                    bet_amount = bet_amount * 2  # double the bet amount on loss
                    # if the minimum amount is higher than the epiosde winnings - bet amount (basically checking can we afford the doubled bet)
                    if minimum_amount > episode_winnings - bet_amount:
                        # if we can't afford the doubled bet, bet the difference between our total balance and the minimum amount.
                        bet_amount = episode_winnings - minimum_amount
                tracked_amount = np.append(tracked_amount, np.array([episode_winnings]))  # add to tracking for current ep

        if episode_winnings <= minimum_amount and len(tracked_amount) < 1000:
            incomplete = 1000 - len(tracked_amount)
            tracked_amount = np.append(tracked_amount, np.full((1, incomplete), episode_winnings))

        elif episode_winnings >= 80 and len(tracked_amount) < 1000:
            incomplete = 1000 - len(tracked_amount)
            tracked_amount = np.append(tracked_amount, np.full((1, incomplete), episode_winnings))

        tracking_all[i] = tracked_amount
    return tracking_all

def generate_1000sim_mean_plot_with_limit():
    """
     This function will run 1000 simulations with a lower limit and plot the mean episode_winnings for every spin in each simulation.
     """
    win_prob = 18/38
    sim_out = simulate_episodes_with_limit(win_prob, 1000)
    col_means = np.mean(sim_out, axis=0)
    col_stds = np.std(sim_out, axis=0)
    plus_std = col_means + col_stds
    minus_std = col_means - col_stds
    with open('p1_results.txt', 'a') as f:
        f.write('results for 1000 simulations with betting limit:\n')
        f.write(f'\nmax:{sim_out.max()}\n')
        f.write(f'\nmin:{sim_out.min()}\n')
        f.write(f'\n{sim_out}\n')
        f.write(f'means: {col_means}\n')
        f.write(f'standard deviations: {col_stds}\n')
    plt.figure()
    plt.plot(col_means)
    plt.plot(plus_std)
    plt.plot(minus_std)
    plt.legend(['mean', 'mean + (std)', 'mean - (std)'])
    plt.title('Average Winnings at each Spin Number with Limit')
    plt.xlabel('Spin Number')
    plt.ylabel('Average Winnings')
    plt.xlim([0, 300])
    plt.ylim([-256, 100])
    plt.savefig('images/1000_successive_episodes_mean_with_limit.png')
    plt.close()

def generate_1000sim_median_plot_with_limit():
    """
    This function will run 1000 simulations with a lower limit and plot the median episode_winnings for every spin in each simulation.
    """
    win_prob = 18/38
    sim_out = simulate_episodes_with_limit(win_prob, 1000)
    col_median = np.median(sim_out, axis=0)
    col_stds = np.std(sim_out, axis=0)
    plus_std = col_median + col_stds
    minus_std = col_median - col_stds
    with open('p1_results.txt', 'a') as f:
        f.write(f'medians: {col_median}\n')
    plt.figure()
    plt.plot(col_median)
    plt.plot(plus_std)
    plt.plot(minus_std)
    plt.legend(['median', 'median + (std)', 'median - (std)'])
    plt.title('Median Winnings at each Spin Number with Limit')
    plt.xlabel('Spin Number')
    plt.ylabel('Median Winnings')
    plt.xlim([0, 300])
    plt.ylim([-256, 100])
    plt.savefig('images/1000_successive_episodes_median_with_limit.png')
    plt.close()

def test_code():
    """
    Generate every plot for this experiment with a fixed RNG seed
    so results are reproducible from run to run.
    """
    np.random.seed(42)
    generate_10sim_plot()
    generate_1000sim_mean_plot()
    generate_1000sim_median_plot()
    generate_1000sim_mean_plot_with_limit()
    generate_1000sim_median_plot_with_limit()

if __name__ == "__main__":
    test_code()
