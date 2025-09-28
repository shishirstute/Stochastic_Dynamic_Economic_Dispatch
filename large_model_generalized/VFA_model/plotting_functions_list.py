import matplotlib.pyplot as plt
from collections import defaultdict

def plot_value_function(value_function_cost):
    """
    value_function_cost[(gen, time, decision)] = cost
    Creates/updates one figure per (gen, time).
    """
    # group data by (gen, time)
    grouped = defaultdict(list)
    for (g, t, d), v in value_function_cost.items():
        grouped[(g, t)].append((d, v))

    for (g, t), pts in sorted(grouped.items()):
        pts.sort(key=lambda p: p[0])  # sort by decision
        xs = [d for d, _ in pts]
        ys = [v for _, v in pts]

        # use figure number based on (gen,time) so the same window is reused
        fig_num = 1000 + g*10 + t   # unique ID per (gen,time)
        plt.figure(num=fig_num)
        # plt.clf()  # clear previous contents
        plt.plot(xs, ys)
        plt.xlabel("Decision")
        plt.ylabel("Value function cost")
        plt.title(f"Generator {g}, Time {t}")
        plt.grid(True)
        plt.show()

    # plt.pause(0.001)  # refresh plots
