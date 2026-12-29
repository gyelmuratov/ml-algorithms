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

#-----------Polinomial Regressiya-----------#
# 1. Ma'lumot (egri: y = x2 + 1) lekin model buni bilmaydi
x = np.array([1, 2, 3, 4])
y = np.array([2, 5, 10, 17])
m = len(x)

# 2. Avval oddiy to'g'ri chiziq (1-daraja) bilan urunib ko'ramiz
X_b_lin = np.column_stack([np.ones(m), x])      # [1, x]
w_lin = np.linalg.inv(X_b_lin.T @ X_b_lin) @ X_b_lin.T @ y

y_hat_lin = X_b_lin @ w_lin
mse_lin = np.mean((y_hat_lin-y)**2)

print("To'g'ri chiziq:")
print(f" b = {w_lin[0]:.2f}, w1 = {w_lin[1]:.2f}")
print(f"bashorat = {y_hat_lin}")
print(f" MSE = {mse_lin:.4f}")

#---------Polinomial  (2-daraja):  x2 ustun qo'shamiz
X_poly = np.column_stack([x, x ** 2])
X_b = np.column_stack([np.ones(m), X_poly])
print("\nX_b:\n", X_b)

XtX = X_b.T @ X_b
Xty = X_b.T @ y
print("XtX:\n", XtX)
print("Xty:", Xty)

w_toliq = np.linalg.inv(XtX) @ Xty
b = w_toliq[0]
w = w_toliq[1:]

y_hat = X_b @ w_toliq
mse = np.mean((y_hat - y) ** 2)

print("\nPolinom (2-daraja):")
print(f"  b = {b:.2f}, w1 = {w[0]:.2f}, w2 = {w[1]:.2f}")
print(f"  bashorat = {np.round(y_hat, 2)}")
print(f"  MSE = {mse:.4f}")

# 4. Yangi nuqta uchun bashorat: x = 5

x_yangi = 5
y_yangi = b + w[0] * x_yangi + w[1] * x_yangi ** 2
print(f"\nx = 5 uchun bashorat: {y_yangi:.2f}")     # 5² + 1 = 26

#----------- 5. scikit learn bilsh --------------#
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly_sk = poly.fit_transform(x.reshape(-1, 1))
print("PolynomialFeatures natijasi: ", X_poly_sk)

model = LinearRegression()
model.fit(X_poly_sk, y)
print(f"scikit-learn: w = {np.round(model.coef_, 2)}, b = {model.intercept_:.2f}")

x_yangi_sk = poly.transform([[5]])
print("x = 5 uchun:", model.predict(x_yangi_sk))