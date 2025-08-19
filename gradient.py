from inspect import signature
from autograd import elementwise_grad
import numpy as np

def getNumberOfArgumentsInFunction(function):
    '''
    :param function: Function for which the number of accepted arguments is returned
    :return: Number of arguments of the given function
    '''
    sig = signature(function)
    params = sig.parameters
    return len(params)


def gradient(function, startingpoint, learningrate, iterations, epsilon):
    '''
    Function that implements the simple gradient descent algorithm.

    :param function: Objective function on which gradient descent is applied
    :param startingpoint: Initial point
    :param learningrate: Step size
    :param iterations: Maximum number of iterations
    :param epsilon: Threshold value for the difference between the function value
                    at the current point and the function value at the previous point
    :return: Final value of the objective function,
             list of all computed function values during the algorithm,
             list of points corresponding to those function values
    '''
    history = []  # list storing the objective function values
    points = []   # list storing the points at which the function is evaluated
    start = startingpoint  # variable storing the previous point
    dimensions = getNumberOfArgumentsInFunction(function)  # number of arguments of the given function

    if(len(startingpoint) < dimensions):
        raise ValueError(f'Given function expects {dimensions} arguments, '
                         f'but given starting point contains only {len(startingpoint)}')

    for i in range(iterations):
        point = []  # list representing the gradient vector for the current point
        for dimension in range(dimensions):
            derivative = elementwise_grad(function, argnum=dimension)  # compute partial derivative
            point.append(derivative(*start))  # append derivative value for the current dimension

        next = start - learningrate * np.array(point)  # update step: subtract gradient * step size

        difference = abs(function(*start) - function(*next))  # difference between new and previous function values

        history.append(function(*start))  # save function value
        points.append(start)  # save point

        if(difference < epsilon):  # check if difference is below threshold
            break

        start = next  # update the current point

    return start, history, points
