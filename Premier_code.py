import numpy as np

X = np.array([
    [16, 3200, 0],
    [16, 3600, 0],
    [32, 3200, 0],
    [32, 3600, 0],
    [16, 5600, 1],
    [32, 5600, 1]
])

y = np.array([80, 95, 150, 170, 120, 220])

w = np.array([0.0, 0.0, 0.0])
b = 0.0

np.random.seed(42)

indice =  np.random.permutation(len(X))
X = X[indice]
y = y[indice]

split = int(0.8 * len(X))

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

x_train_cont = X_train[:, :2]
x_test_cont = X_test[:, :2]
        
mean = np.mean(x_train_cont, axis=0)
std = np.std(x_train_cont, axis=0)

X_train_cont_norm = (x_train_cont - mean) / std
X_test_cont_norm = (x_test_cont - mean) / std

x_train_type = X_train[:, 2].reshape(-1, 1)
x_test_type = X_test[:, 2].reshape(-1, 1)

X_train_norm = np.hstack((X_train_cont_norm, x_train_type))
X_test_norm = np.hstack((X_test_cont_norm, x_test_type))

learning_rate = 0.01
iterations = 1000

for i in range(iterations):

    # Prédiction
    y_pred = X_train_norm.dot(w) + b
    y_pred_test = X_test_norm.dot(w) + b    
    # Erreur
    error = y_pred - y_train

    # Coût
    mse = np.mean(error**2)
    mse_test = np.mean((y_pred_test - y_test)**2)
    # Gradients
    grad_w = np.mean(error.reshape(-1, 1) * X_train_norm, axis=0)
    grad_b = np.mean(error)

    # Mise à jour
    w = w - learning_rate * grad_w
    b = b - learning_rate * grad_b

    # Affichage
    if i % 100 == 0:
        print(f"iteration {i} : w={w}, b={b:.4f}, mse={mse:.4f}, mse_test={mse_test:.4f}")
        
# =========================
# 4. RESULTAT FINAL
# =========================

print("\nModèle final :")
print("w =", w)
print("b =", b)

x_new =  np.array([16, 3200, 0])

x_new_cont = x_new[:2].reshape(1, -1)

x_new_cont_norm = (x_new_cont - mean) / std

x_new_norm = np.hstack((x_new_cont_norm, x_new[2].reshape(1, -1)))

y_new = x_new_norm.dot(w) + b

print("prix estimé :", y_new)