# Gradient Descent -- Python Implementation

## Overview

This project implements and visualizes the **gradient descent
algorithm** for simple mathematical functions.\
It includes:
- Core implementation of gradient descent,
- Utility for detecting the number of arguments in a function,
- Visualizations of the optimization process (linear and logarithmic
scales, contour plots).

------------------------------------------------------------------------

## Files

### 1. `gradient.py`

Contains the implementation of the gradient descent algorithm.

``` python
from inspect import signature
from autograd import elementwise_grad
import numpy as np
```

#### Functions

-   **`getNumberOfArgumentsInFunction(function)`**\
    Returns the number of arguments a given function accepts.

    ``` python
    getNumberOfArgumentsInFunction(simpleFunction)  
    # Output: 2
    ```

-   **`gradient(function, startingpoint, learningrate, iterations, epsilon)`**\
    Core gradient descent algorithm.

    **Parameters:**

    -   `function`: objective function,
    -   `startingpoint`: initial vector,
    -   `learningrate`: step size,
    -   `iterations`: maximum number of iterations,
    -   `epsilon`: convergence threshold.

    **Returns:**

    -   Final point,
    -   History of function values,
    -   History of visited points.

------------------------------------------------------------------------

### 2. `main.py` (visualization and experiments)

Imports `gradient` and defines **objective functions** + **visualization
utilities**.

#### Functions

-   **`simpleFunction(x1, x2)`** → ( f(x) = x_1\^2 + x_2\^2 )

-   **`matyasFunction(x1, x2)`** → Matyas test function.

-   **`stepRelationshipLinear(...)`**\
    Plots convergence in **linear scale** for multiple step sizes.

-   **`stepRelationshipLogarithmic(...)`**\
    Plots convergence in **logarithmic scale**.

-   **`researchInitial(...)`**\
    Compares convergence from multiple starting points.

-   **`visualize_fun(...)`**\
    Creates a **contour plot** of the objective function with the
    gradient descent trajectory.

------------------------------------------------------------------------

## Usage

``` bash
python main.py
```

### Example Parameters

``` python
max_iters = 100000
epsilon = 1e-12
initial = [-7.2, 4.3]
steps = [0.6, 0.3, 0.1, 0.05, 0.01]
```

------------------------------------------------------------------------

## Dependencies

-   `numpy`
-   `matplotlib`
-   `autograd`

Install with:

``` bash
pip install numpy matplotlib autograd
```