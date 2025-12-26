import numpy as np

class LogisticRegression:
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    def __init__(self, step_size=0.01, max_iter=1000000, eps=1e-5,
                 theta_0=None, verbose=True):
        """
        Args:
            step_size: Step size for iterative solvers only.
            max_iter: Maximum number of iterations for the solver.
            eps: Threshold for determining convergence.
            theta_0: Initial guess for theta. If None, use the zero vector.
            verbose: Print loss values during training.
        """
        self.theta = theta_0
        self.step_size = step_size
        self.max_iter = max_iter
        self.eps = eps
        self.verbose = verbose

    def fit(self, x, y):
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (n_examples, dim).
            y: Training example labels. Shape (n_examples,).
        """
        # *** START CODE HERE ***
        if self.theta is None:
            theta = np.zeros(x.shape[1])

        #theta = np.zeros(x.shape[1])
        # lets take g(z) and we know g'(z) = g(z) (1- g(z))
        i = 0
        for i in range(self.max_iter):    
            prev_theta = theta
            g_z = 1. / (1 + np.exp(-x.dot(theta)))
            g_z_d = np.dot(x.T ,g_z - y)
            #MSg_z_d = g_z.dot(1 - g_z)
            d = np.diag(g_z * (1 - g_z))
            H = x.T @ d @ x
            #MSself.theta -= np.linalg.solve(H, g_z_d)
            delta = np.linalg.solve(H, g_z_d)
            theta = theta - delta
            print(prev_theta , theta, delta)
            if np.linalg.norm(prev_theta - theta) < self.eps:
                print('Converged in %d iterations' % i , theta)
                self.theta = theta
                return self.theta

        # *** END CODE HERE ***

    def predict(self, x):
        """Return predicted probabilities given new inputs x.

        Args:
            x: Inputs of shape (n_examples, dim).

        Returns:
            Outputs of shape (n_examples,).
        """
        # *** START CODE HERE ***
        g_z = 1. / (1 + np.exp(-x.dot(self.theta)))
        return g_z
        # *** END CODE HERE ***
