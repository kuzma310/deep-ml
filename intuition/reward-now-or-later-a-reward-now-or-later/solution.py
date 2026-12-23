def worth(rewards, patience):
    # rewards: the reward at each coming step, starting with right now
    # patience: what a reward one step later is worth, as a share of the same reward now (0 to 1)
    # return what the whole list is worth right now
    total = 0
    for i, reward in enumerate(rewards):
        total += reward * patience ** i
    return total
    pass
