import numpy as np

X = np.array([
        [8, 2400, 0],
        [8, 3200, 0],
        [8, 3600, 0],
        [16, 2400, 0],
        [16, 3200, 0],
        [16, 3600, 0],
        [32, 3200, 0],
        [32, 3600, 0],
        [64, 3200, 0],
        [64, 3600, 0],
        [8, 4800, 1],
        [8, 5200, 1],
        [16, 4800, 1],
        [16, 5200, 1],
        [16, 5600, 1],
        [32, 4800, 1],
        [32, 5200, 1],
        [32, 6000, 1],
        [64, 4800, 1],
        [64, 5200, 1],
        [64, 6000, 1],
        [16, 3000, 0],
        [32, 3000, 0],
        [16, 6000, 1],
        [8, 6000, 1],
        [16, 4800, 1],
        [16, 5200, 1],
        [8, 4800, 1],
        [32, 4800, 1],
        [16, 3600, 0],
        [32, 3600, 0],
        [64, 3600, 0],
        [8, 3600, 0],
        [16, 6000, 1],
        [32, 6000, 1],
        [8, 3600, 1],    
        [16, 3600, 1],    
        [32, 3600, 1],    
        [16, 4800, 0],    
        [32, 4800, 0],
])

y = np.array([ 25, 30, 34, 45, 55, 63, 92, 108, 178, 205, 48, 58, 78, 90, 105, 138, 155, 185, 255, 285, 335, 52, 88, 95, 70, 72, 76, 44, 118, 68, 115, 215, 39, 92, 148, 42, 72, 120, 68, 125])

w = np.array([0.0, 0.0, 0.0, 0.0])
b = 0.0

capacite = X[:, 0].reshape(-1, 1)
frequence = X[:, 1].reshape(-1, 1)
type_ram = X[:, 2].reshape(-1, 1)

capacite_carre = capacite ** 2

X = np.hstack((capacite, capacite_carre, frequence, type_ram))

np.random.seed(42)

indice =  np.random.permutation(len(X))
X = X[indice]
y = y[indice]

split = int(0.8 * len(X))

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

x_train_cont = X_train[:, :3]
x_test_cont = X_test[:, :3]
        
mean = np.mean(x_train_cont, axis=0)
std = np.std(x_train_cont, axis=0)

X_train_cont_norm = (x_train_cont - mean) / std
X_test_cont_norm = (x_test_cont - mean) / std

x_train_type = X_train[:, 3].reshape(-1, 1)
x_test_type = X_test[:, 3].reshape(-1, 1)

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
        

# RESULTAT FINAL


print("\nModèle final :")
print("w =", w)
print("b =", b)

x_new =  np.array([16,16**2, 3200, 0])

x_new_cont = x_new[:3].reshape(1, -1)

x_new_cont_norm = (x_new_cont - mean) / std

x_new_norm = np.hstack((x_new_cont_norm, x_new[3].reshape(1, -1)))

y_new = x_new_norm.dot(w) + b

print("prix estimé :", y_new)