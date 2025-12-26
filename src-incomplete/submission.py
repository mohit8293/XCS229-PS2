import numpy as np
import util
import sys

### NOTE : You need to complete logreg implementation first!
from logreg import LogisticRegression

# Character to replace with sub-problem letter in plot_path/save_path
WILDCARD = 'X'

def main_posonly(train_path, valid_path, test_path, save_path):
    """Problem 2: Logistic regression for incomplete, positive-only labels.

    Run under the following conditions:
        1. on t-labels,
        2. on y-labels,
        3. on y-labels with correction factor alpha.

    Args:
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        save_path: Path to save predictions.
    
    NOTE: You need to complete logreg implementation first (see class above)!!!
    """
    output_path_true = save_path.replace(WILDCARD, 'true')
    output_path_naive = save_path.replace(WILDCARD, 'naive')
    output_path_adjusted = save_path.replace(WILDCARD, 'adjusted')

    plot_path = save_path.replace('.txt', '.png')
    plot_path_true = plot_path.replace(WILDCARD, 'true')
    plot_path_naive = plot_path.replace(WILDCARD, 'naive')
    plot_path_adjusted = plot_path.replace(WILDCARD, 'adjusted')

    # Problem (2a): Train and test on true labels (t)
    full_predictions = fully_observed_predictions(train_path, test_path, output_path_true, plot_path_true)

    # Problem (2b): Train on y-labels and test on true labels
    naive_predictions, clf = naive_partial_labels_predictions(train_path, test_path, output_path_naive, plot_path_naive)

    # Problem (2f): Apply correction factor using validation set and test on true labels
    alpha = find_alpha_and_plot_correction(clf, valid_path, test_path, output_path_adjusted, plot_path_adjusted, naive_predictions)

    return

def fully_observed_predictions(train_path, test_path, output_path_true, plot_path_true):
    """
    Problem (2a): Fully Observable Binary Classification Helper Function

    Args:
        train_path: Path to CSV file containing dataset for training.
        test_path: Path to CSV file containing dataset for testing.
        output_path_true: Path to save observed predictions
        plot_path_true: Path to save the plot using plot_posonly util function
    Return:
        full_predictions: tensor of predictions returned from applied LogReg classifier prediction
    """
    full_predictions = None
    # Problem (2a): Train and test on true labels (t)
    # Make sure to save predicted probabilities to output_path_true using np.savetxt()
    # *** START CODE HERE ***
    #x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    data = np.loadtxt(train_path, delimiter=",", skiprows=1)
    x_train = data[:,1:3]
    t_train = data[:,0:1].reshape(-1)
    y_train = data[:, 3:4].reshape(-1)
    x_train = np.concatenate([np.ones((x_train.shape[0], 1)), x_train], axis=1)
    clf = LogisticRegression()
    theta = clf.fit(x_train, t_train)
    print (theta)
    clf.theta = theta
    #x_eval, y_eval = util.load_dataset(valid_path, add_intercept=True)
    data1 = np.loadtxt(test_path, delimiter=",", skiprows=1)
    x_eval = data1[:,1:3]
    t_eval = data1[:,0:1].reshape(-1)
    x_eval = np.concatenate([np.ones((x_eval.shape[0], 1)), x_eval], axis=1)
    g_z = clf.predict(x_eval)
    full_predictions = g_z
    print (full_predictions)
    yhat = g_z > 0.5
    print('LR Accuracy: %.2f' % np.mean( (yhat == 1) == (g_z == 1)))
    np.savetxt(output_path_true, g_z)
    util.plot(x_eval, t_eval, clf.theta, plot_path_true)
    x_eval = util.add_intercept(x_eval)
    # *** END CODE HERE ***
    return full_predictions

def naive_partial_labels_predictions(train_path, test_path, output_path_naive, plot_path_naive):
    """
    Problem (2b): Naive Partial Labels Binary Classification Helper Function

    Args:
        train_path: Path to CSV file containing dataset for training.
        test_path: Path to CSV file containing dataset for testing.
        output_path_naive: Path to save observed predictions
        plot_path_naive: Path to save the plot using plot_posonly util function
    Return:
        naive_predictions: tensor of predictions returned from applied LogReg prediction
        clf: Logistic Regression classifier (will be reused for 2f)
    """
    naive_predictions = None
    clf = None
    # Problem (2b): Train on y-labels and test on true labels
    # Make sure to save predicted probabilities to output_path_naive using np.savetxt()
    # *** START CODE HERE ***
    data = np.loadtxt(train_path, delimiter=",", skiprows=1)
    x_train = data[:,1:3]
    t_train = data[:,0:1].reshape(-1)
    y_train = data[:, 3:4].reshape(-1)
    x_train = np.concatenate([np.ones((x_train.shape[0], 1)), x_train], axis=1)
    clf = LogisticRegression()
    theta = clf.fit(x_train, y_train)
    print (theta)
    clf.theta = theta
    #x_eval, y_eval = util.load_dataset(valid_path, add_intercept=True)
    data1 = np.loadtxt(test_path, delimiter=",", skiprows=1)
    x_eval = data1[:,1:3]
    t_eval = data1[:,0:1].reshape(-1)
    x_eval = np.concatenate([np.ones((x_eval.shape[0], 1)), x_eval], axis=1)
    g_z = clf.predict(x_eval)
    naive_predictions = g_z
    print (naive_predictions)
    yhat = g_z > 0.5
    print('LR Accuracy: %.2f' % np.mean( (yhat == 1) == (g_z == 1)))
    np.savetxt(output_path_naive, g_z)
    util.plot_posonly(x_eval, t_eval, clf.theta, plot_path_naive, correction=1.0)
    x_eval = util.add_intercept(x_eval)
    # *** END CODE HERE ***
    return naive_predictions, clf

def find_alpha_and_plot_correction(clf, valid_path, test_path, output_path_adjusted, plot_path_adjusted, naive_predictions):
    """
    Problem (2f): Alpha Correction Binary Classification Helper Function

    Args:
        clf: Logistic regression classifier from part 2b
        valid_path: Path to CSV file containing dataset for validation.
        test_path: Path to CSV file containing dataset for testing.
        output_path_adjusted: Path to save observed predictions
        plot_path_adjusted: Path to save the plot using plot_posonly util function
        naive_predictions: tensor of predictions returned from applied LogReg prediction from 2b
    Return:
        alpha: corrected alpha value
    """
    alpha = None
    # Problem (2f): Apply correction factor using validation set and test on true labels
    # Plot and use np.savetxt to save outputs to output_path_adjusted
    # *** START CODE HERE ***
    valid1 = np.loadtxt(valid_path, delimiter=",", skiprows=1)
    x_valid = valid1[:,1:3]
    t_valid = valid1[:,0:1].reshape(-1)
    y_valid = valid1[:, 3:4].reshape(-1)
    x_valid = np.concatenate([np.ones((x_valid.shape[0], 1)), x_valid], axis=1)
    # will use x_valid for prediction
    #predic, clf =  naive_partial_labels_predictions()
    x_valid_pos = x_valid[y_valid == 1]

    valid_set_prediction = clf.predict(x_valid_pos)
    alpha = np.mean(valid_set_prediction)
    corrected_pred = naive_predictions / alpha
    
    print (corrected_pred)
    yhat = corrected_pred > 0.5
    print('LR Accuracy: %.2f' % np.mean( (yhat == 1) == (corrected_pred == 1)))
    
    data1 = np.loadtxt(test_path, delimiter=",", skiprows=1)
    x_eval = data1[:,1:3]
    t_eval = data1[:,0:1].reshape(-1)
    x_eval = np.concatenate([np.ones((x_eval.shape[0], 1)), x_eval], axis=1)
    
    # Save corrected predictions
    np.savetxt(output_path_adjusted, corrected_pred)

    # Plot corrected predictions vs true labels
    util.plot_posonly(x_eval, t_eval, clf.theta, plot_path_adjusted, correction= alpha)
    #util.plot_posonly(x_eval, t_eval, corrected_pred, plot_path_adjusted, correction=alpha)
    #x_eval = util.add_intercept(x_eval)
    # *** END CODE HERE ***
    return alpha

if __name__ == "__main__":
    '''
    Start of Problem 2: Incomplete, Positive-Only Labels
    '''
    main_posonly(train_path='train.csv',
        valid_path='valid.csv',
        test_path='test.csv',
        save_path='posonly_X_pred.txt')
