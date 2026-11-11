import numpy as np

def posterior(X, y, m0, S0, sigma2):
    S0_inv = np.linalg.inv(S0)

    SN = np.linalg.inv(S0_inv + (X.T @ X) / sigma2)

    mN = SN @ (S0_inv @ m0 + (X.T @ y) / sigma2)

    return mN, SN

def sequential_posterior(X, y, m0, S0, sigma2):
    m = m0.copy()
    S = S0.copy()

    means = []

    for i in range(len(y)):
        x = X[i:i+1].T
        yi = y[i]

        S_inv = np.linalg.inv(S)

        S = np.linalg.inv(S_inv + (x @ x.T) / sigma2)

        m = S @ (S_inv @ m + (x.flatten() * yi) / sigma2)

        means.append(m.copy())

    return m, S, np.array(means)

def predictive(X_test, mN, SN, sigma2):
    mean = X_test @ mN

    var = sigma2 + np.sum((X_test @ SN) * X_test, axis=1)

    return mean, var