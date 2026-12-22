import numpy as np

# Malumot
x = np.array([1, 2, 3])
y = np.array([3, 5, 7])     # haqiqiy javob w = 2, b = 1

# Boshlangich qiymatlar
w = 0.0
b = 0.0
lr = 0.1    

for qadam in range(1001):
    # bashorat
    y_hat = w * x + b

    # xato va loss
    xato =  y_hat - y
    loss = np.mean(xato ** 2)

    # Gradientlar
    dw = 2 * np.mean(xato * x)
    db = 2 * np.mean(xato)

    # Yangilash
    w = w - lr * dw    
    b = b - lr * db     

    if qadam < 4 or qadam % 200 == 0:
        print(f"qadam {qadam:4d} | w = {w:.4f} | b = {b:.4f} | loss = {loss:.4f}")

print(f"\nTopilgan: w = {w:.3f}, b = {b:.3f}")