import numpy as np

class GDA:
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDA()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    def __init__(self, theta_0=None, verbose=True):
        """
        Args:
            theta_0: Initial guess for theta. If None, use the zero vector.
            verbose: Print loss values during training.
        """
        self.theta = theta_0
        self.verbose = verbose

    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y by updating
        self.theta.

        Args:
            x: Training example inputs. Shape (n_examples, dim).
            y: Training example labels. Shape (n_examples,).
        """
        # *** START CODE HERE ***
        #print(x)
        #x = ((x - x.mean(axis=0)))
        if self.theta is None:
            theta = np.zeros(x.shape[1])
        n = y.shape[0]
        d = x.shape[1]
        phi = np.sum(y)/n
        mu_0 = x[y == 0].mean(axis=0)
        mu_1 = x[y == 1].mean(axis = 0)
        #x = np.where(y[:, None] == 1, x - mu_1, x - mu_0)
        #x = np.sqrt(x)        
        print (d, mu_0,mu_1)         
        var = np.zeros((d, d))
        for i in range(n):
            mu_yi = mu_1 if y[i] == 1 else mu_0
            diff = (x[i] - mu_yi).reshape(-1, 1)
            var += diff @ diff.T
        var /= n
        print ('phi , negative_eg , positive_eg , var')
        print (phi , mu_0 , mu_1 , var)
        var_inv = np.linalg.inv(var)
        theta = np.dot((mu_1 - mu_0), var_inv)
        print (mu_1 , mu_1.shape , var_inv.shape)
        theta0 = ( -0.5 * mu_1.T @ var_inv @ mu_1 + 0.5 * mu_0.T @ var_inv @ mu_0 + np.log(phi / (1 - phi)) )        
        print (theta , theta0)
        self.theta = np.concatenate([[theta0], theta])
        #g_z = 1. / (1 + np.exp(-x.dot(theta)))
        #g_z_d = np.dot(x.T ,g_z - y)
        var_neg = np.zeros((d, d))
        t = x[y == 0]
        n = t.shape[0]
        for i in range(n):
            mu_yi = mu_0
            diff = (t[i] - mu_yi).reshape(-1, 1)
            var_neg += diff @ diff.T
        var_neg /= n
        
        var_pos = np.zeros((d, d))
        t = x[y == 1]
        n = t.shape[0]
        for i in range(n):
            mu_yi = mu_1
            diff = (t[i] - mu_yi).reshape(-1, 1)
            var_pos += diff @ diff.T
        var_pos /= n
        print ('phi , negative_eg , positive_eg , var_neg , var_pos')
        print (phi , mu_0 , mu_1 , var_neg , var_pos)

        # *** END CODE HERE ***
        
    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (n_examples, dim).

        Returns:
            Outputs of shape (n_examples,).
        """
        # *** START CODE HERE ***
        #x_appended = np.concatenate([np.ones((x.shape[0], 1)), x], axis=1) 
        #x_appended.shape
        g_z =  1. / (1 + np.exp(-x.dot(self.theta)))
        return g_z
        # *** END CODE HERE
