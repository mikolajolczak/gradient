import numpy as np
import matplotlib.pyplot as plt
from gradient import gradient


def simpleFunction(x1, x2):
    return x1 ** 2 + x2 ** 2


def matyasFunction(x1, x2):
    return 0.26 * (x1 ** 2 + x2 ** 2) - 0.48 * x1 * x2


def stepRelationshipLinear(initial, max_iters, epsilon, list_of_steps, function, title):
    '''
    Function that plots the relationship between the objective function value
    and the iteration number in a linear scale.

    :param initial: Starting point
    :param max_iters: Maximum number of iterations
    :param epsilon: Threshold value for difference
    :param list_of_steps: List of considered step sizes
    :param function: Function for which the experiment is performed
    :param title: Plot title
    '''
    for step in list_of_steps:
        optimum, history, points = gradient(function, initial, step, max_iters, epsilon)
        plt.plot(np.array(range(len(history))), np.array(history), label=f'Step size: {step}')
    plt.xlabel('Iteration number')
    plt.ylabel('Function value')
    plt.title(title)
    plt.legend()
    plt.show()


def stepRelationshipLogarithmic(initial, max_iters, epsilon, list_of_steps, function, title):
    '''
    Function that plots the relationship between the objective function value
    and the iteration number in a logarithmic scale.

    :param initial: Starting point
    :param max_iters: Maximum number of iterations
    :param epsilon: Threshold value for difference
    :param list_of_steps: List of considered step sizes
    :param function: Function for which the experiment is performed
    :param title: Plot title
    '''
    for step in list_of_steps:
        optimum, history, points = gradient(function, initial, step, max_iters, epsilon)
        plt.plot(np.array(range(len(history))), np.array(history), label=f'Step size: {step}')
    plt.xlabel('Iteration number')
    plt.ylabel('Function value')
    plt.legend()
    plt.title(title)
    plt.yscale('log')
    plt.show()


def researchInitial(initials, max_iters, epsilon, step, function, title):
    '''
    Function that visualizes the behavior of the simple gradient descent algorithm.

    :param initials: List of starting points
    :param max_iters: Maximum number of iterations
    :param epsilon: Threshold value for difference
    :param step: Step size
    :param function: Function for which the experiment is performed
    :param title: Plot title
    '''
    for initial in initials:
        optimum, history, points = gradient(function, initial, step, max_iters, epsilon)
        new_title = title + f' for starting point {initial}'
        visualize_fun(function, np.array(points), new_title)


def visualize_fun(obj_fun: callable, trajectory: np.ndarray, title):
    min_x, min_y = trajectory[-1]
    MIN_X = 10
    MAX_X = 10
    PLOT_STEP = 100

    x1 = np.linspace(-MIN_X, MAX_X, PLOT_STEP)
    x2 = np.linspace(-MIN_X, MAX_X, PLOT_STEP)
    X1, X2 = np.meshgrid(x1, x2)
    Z = obj_fun(X1, X2)

    plt.figure(figsize=(8, 6))
    plt.pcolormesh(X1, X2, Z, cmap='viridis', shading='auto')
    plt.colorbar(label='Objective Function Value')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title(title)

    plt.plot(trajectory[:, 0], trajectory[:, 1], marker='o', color='red', label='Gradient Descent Steps', alpha=0.5)
    plt.scatter(min_x, min_y, color='yellow', zorder=2, label='Minimum found by gradient descent')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    max_iters = 100000  # maximum number of iterations
    epsilon = 1e-12  # minimal difference value
    initial = [-7.2, 4.3]  # starting point for task 2
    steps = [0.6, 0.3, 0.1, 0.05, 0.01]  # list of considered step sizes for task 2

    # Task 2
    stepRelationshipLinear(initial, max_iters, epsilon, steps, simpleFunction,
                           f'Relationship between function f value and number of iterations\n for starting point {initial}')
    stepRelationshipLogarithmic(initial, max_iters, epsilon, steps, simpleFunction,
                                f'Relationship between function f value and number of iterations\n for starting point {initial}')

    initials = [[10.0, 10.0], [-10.0, 5.0], [7.5, -8.0]]  # list of starting points for task 3
    step = 0.3  # fixed step size for task 3

    # Task 3
    stepRelationshipLinear(initial, max_iters, epsilon, steps, matyasFunction,
                           f'Relationship between function g value and number of iterations\n for starting point {initial}')
    stepRelationshipLogarithmic(initial, max_iters, epsilon, steps, matyasFunction,
                                f'Relationship between function g value and number of iterations\n for starting point {initial}')
    researchInitial(initials, max_iters, epsilon, step, simpleFunction, 'Visualization of function f')
    researchInitial(initials, max_iters, epsilon, step, matyasFunction, 'Visualization of function g')
