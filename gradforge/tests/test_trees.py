import numpy as np


def gini(array: np.ndarray) -> float:
    element_counter: dict = {}
    for element in array:
        if element not in element_counter:
            element_counter[element] = 1
        else:
            element_counter[element] += 1

    raw_probabilities = list(element_counter.values())
    gini_probabilities = [(p / len(array)) ** 2 for p in raw_probabilities]
    return 1 - sum(gini_probabilities)

def weighted_gini(y_left: np.ndarray, y_right: np.ndarray) -> float:
    left_gini = len(y_left)/(len(y_left) + len(y_right)) * gini(y_left)
    right_gini = len(y_right)/(len(y_left) + len(y_right)) * gini(y_right)

    return left_gini + right_gini
    
def generate_tresholds(array: np.ndarray) -> list:
    tresholds: list = []
    e_last = None
    for e in array:
        if e_last is None:
            e_last = e
            continue
        tresholds.append((e_last+e)/2)
        e_last = e
    return tresholds

def split_by_treshold(array_x: np.ndarray, array_y: np.ndarray, treshold: float) -> tuple[list]:
    mask = array_x <= treshold

    return (array_x[mask], array_x[~mask], array_y[mask], array_y[~mask])

def find_best_split(array_x: np.ndarray, array_y: np.ndarray) -> float:
    array_x, array_y = sort_input(array_x, array_y)
    best_treshold = None
    best_feature = None
    min_gini = None
    for i in range(array_x.shape[1]):
        tresholds = generate_tresholds(array_x[:, i])
        for treshold in tresholds:
            left_x, right_x, left_y, right_y = split_by_treshold(array_x[:, i], array_y, treshold)
            gini = weighted_gini(left_y, right_y)
            if best_treshold is None:
                best_treshold = treshold
                min_gini = gini
                best_feature = i
                continue
            if gini < min_gini:
                min_gini = gini
                best_treshold = treshold
                best_feature = i

    return best_feature, best_treshold

def sort_input(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray]:
    X, y = zip(*sorted(zip(X, y)))
    return (np.array(X), np.array(y))

# def test_gini():
#     a = [[0], [1], [0], [1]]
#     b = [1, 1, 1, 1]
#     data = [[2], [6], [4], [8]]
#     gini_a = gini(a)
#     gini_b = gini(b)
#     weighted = weighted_gini(a, b)

#     data, a = sort_input(data, a)
#     treshold = find_best_split(data, a)
#     left, right = split_by_treshold(data, treshold=treshold)

#     assert gini_a == 0.5
#     assert gini_b == 0.0
#     assert weighted == 0.25
#     assert left == [2, 4]
#     assert right == [6, 8]

if __name__=="__main__":
    test_gini()