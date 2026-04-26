import random as rand
import numpy as np

class QLearner(object):
    """
    This is a Q learner object.

    :param num_states: The number of states to consider.
    :type num_states: int
    :param num_actions: The number of actions available..
    :type num_actions: int
    :param alpha: The learning rate used in the update rule. Should range between 0.0 and 1.0 with 0.2 as a typical value.
    :type alpha: float
    :param gamma: The discount rate used in the update rule. Should range between 0.0 and 1.0 with 0.9 as a typical value.
    :type gamma: float
    :param rar: Random action rate: the probability of selecting a random action at each step. Should range between 0.0 (no random actions) to 1.0 (always random action) with 0.5 as a typical value.
    :type rar: float
    :param radr: Random action decay rate, after each update, rar = rar * radr. Ranges between 0.0 (immediate decay to 0) and 1.0 (no decay). Typically 0.99.
    :type radr: float
    :param dyna: The number of dyna updates for each regular update. When Dyna is used, 200 is a typical value.
    :type dyna: int
    :param verbose: If “verbose” is True, your code can print out information for debugging.
    :type verbose: bool
    """
    def __init__(
        self,
        num_states=100,
        num_actions=4,
        alpha=0.2,
        gamma=0.9,
        rar=0.5,
        radr=0.99,
        dyna=0,
        verbose=False,
    ):
        """
        Constructor method
        """
        self.num_states = num_states
        self.num_actions = num_actions
        self.A, self.rar, self.radr, self.gma, self.dyna = alpha, rar, radr, gamma, dyna
        self.t_count = np.full((num_states, num_actions), 0.0001)  # prof says low number avoids zero division, in case of no occurance
        self.t = np.zeros((num_states, num_actions, num_states))  # transition matrix
        self.r = np.zeros((num_states, num_actions)) # reward matrix
        self.q = np.zeros((num_states, num_actions))
        self.a = 0
        self.s = 0

    def querysetstate(self, s):
        """
        Update the state without updating the Q-table

        :param s: The new state
        :type s: int
        :return: The selected action
        :rtype: int
        """
        random_probability = rand.random()
        probability_check = self.rar > random_probability
        if probability_check:
            action = rand.randint(0, self.num_actions - 1)
        if not probability_check:
            action = np.argmax(self.q[s])
        self.s = s
        return action

    def query(self, s_prime, r):
        """
        Update the Q table and return an action

        :param s_prime: The new state
        :type s_prime: int
        :param r: The immediate reward
        :type r: float
        :return: The selected action
        :rtype: int
        """
        #pdb.set_trace()
        improved_estimate = (r + (self.gma * self.q[s_prime, np.argmax(self.q[s_prime])]))
        q_prime = ((1 - self.A) * self.q[self.s, self.a]) + (self.A * improved_estimate)
        self.q[self.s, self.a] = q_prime
        if self.dyna > 0:
            self.t_count[self.s, self.a] += 1
            self.t[self.s, self.a, s_prime] += 1
            self.r[self.s, self.a] = ((1 - self.A) * self.r[self.s, self.a]) + (self.A * r)
            for i in range(0, self.dyna):
                random_action = rand.randint(0, self.num_actions - 1)
                random_state = rand.randint(0, self.num_states - 1)
                state_prime = np.argmax(self.t[random_state, random_action])
                improved_estimate = (self.r[random_state, random_action] + (self.gma * self.q[state_prime, np.argmax(self.q[state_prime])]))
                random_q_prime = ((1 - self.A) * self.q[random_state, random_action]) + (self.A * improved_estimate)
                self.q[random_state, random_action] = random_q_prime
        action = self.querysetstate(s_prime)
        self.s = s_prime
        self.a = action
        self.rar = self.rar * self.radr
        return action

if __name__ == "__main__":
    pass
