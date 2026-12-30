====
Math
====

This submodule contains various mathematical functions. Most are re-exported directly from
:mod:`pytensor.tensor` and :mod:`pytensor.tensor.linalg` (see there for full signatures and
details). Doing any kind of math with PyMC random variables, or defining custom likelihoods
or priors, requires you to use these PyTensor expressions rather than NumPy or Python code.

.. rubric:: Example

Use ``pm.math.switch`` to choose between two values based on a condition.
In this changepoint model, the rate of a Poisson process changes on an
unknown day:

.. code-block:: python

    import numpy as np
    import pymc as pm

    counts = np.array([2, 3, 1, 2, 3, 8, 9, 7, 10, 8])
    day = np.arange(len(counts))

    with pm.Model():
        changepoint = pm.DiscreteUniform("changepoint", lower=0, upper=len(counts) - 1)
        early_rate = pm.Exponential("early_rate", 1.0)
        late_rate = pm.Exponential("late_rate", 1.0)

        rate = pm.math.switch(day < changepoint, early_rate, late_rate)
        pm.Poisson("counts", mu=rate, observed=counts)

        idata = pm.sample()

.. automodule:: pymc.math
   :members:
