#---------Chiziqli Regressiya ko'p (xususiyat)------------#
# Bashorat:
#     y_hat = X · w + b
#
# Loss (MSE):
#     J = (1/m) · Σ (y_hat - y)²
#
# w gradienti:
#     dJ/dw = (2/m) · Xᵀ · (y_hat - y)
#
# b gradienti:
#     dJ/db = (2/m) · Σ (y_hat - y)
#
# Yangilash (gradient descent):
#     w = w - lr · dJ/dw
#     b = b - lr · dJ/db


import numpy as np
# Malumot: 3 ta uy, 2 ta xususiyat
X = np.array([[5, 2],
              [8, 3],
              [10, 4]])
y = np.array([35,51,65])

m,n = X.shape
print("Uylar soni (m):", m)
print("Xususiyatlar soni (n):", n)

# Boshlang'ich og'irliklar 
w = np.zeros(n)
b = 0.0

# Bashorat va Loss
y_hat = X @ w + b
xato = y_hat - y
loss = np.mean(xato**2)

# Gradientlar
dw = (2/m) * (X.T @ xato)
db = (2/m) * np.sum(xato)

print("y_hat:", y_hat)
print("loss:", round(loss, 2))
print("dw:", dw)
print("db:", round(db, 2))

#-----------Endi shu masala sikl bilan----------------#

# Malumot 3 ta uy, 2 ta xususiyat (maydon, xonalar)
X = np.array([[5,2],
              [8,3],
              [10,4]])
y = np.array([35, 51 ,65])

m, n = X.shape

# Boshlangich qiymatlar 
w = np.zeros(n)
b = 0.0
lr = 0.01
epochs = 20000

for epoch in range(epochs):
    # 1. bashorat
    y_hat = X @ w + b

    # 2. Xato va LOSS
    xato = y_hat - y
    loss = np.mean(xato**2)

    # 3. Gradientlar
    dw = (2/m) * (X.T @ xato)
    db = (2/m) * np.sum(xato)

    # 4. Yangilash
    w = w - lr *dw
    b = b - lr * db

    if epoch < 3 or epoch % 5000 == 0:
        print(f"epoch {epoch:5d} | w = {np.round(w, 3)} | b = {b:.3f} | loss = {loss:.4f}")

print(f"\nTopilgan: w = {np.round(w, 2)}, b = {b:.2f}")
print("Haqiqiy:  w = [2, 10], b = 5")

#-----------REGRESSIYA →  Normal tenglama
# Normal tenglama: w = (Xᵀ X)⁻¹ Xᵀ y

# 1. Boshiga birlar ustunni qo'shamiz (b uchun)
X_b = np.column_stack([np.ones(m), X])
print("X_b:\n", X_b)

# 2.Formula
XtX = X_b.T @  X_b
Xty = X_b.T @ y
print("XtX:\n", XtX)
print("Xty:\n", Xty)

print("det(XtX):", round(np.linalg.det(XtX), 4))

w_toliq = np.linalg.inv(XtX) @ Xty

b_normal = w_toliq[0]
w_normal = w_toliq[1:]
print(f"\nNormal tenglama: w = {w_normal}, b = {b_normal}")

# 3. scikit learn bilan tekshirish
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X,y)
print(f"scikit-learn: w = {model.coef_}, b = {model.intercept_}")

