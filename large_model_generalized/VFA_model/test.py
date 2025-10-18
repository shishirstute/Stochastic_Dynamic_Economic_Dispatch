import math

def floor_with_isclose(x, eps=1e-5):
    n = round(x)
    if math.isclose(x, n, rel_tol=0.0, abs_tol=eps):
        return int(n)
    return math.floor(x)

x = 23.995
print(floor_with_isclose(x, eps=1e-2))