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

# CALCULUS → Qisman hosila (Partial derivative)
def f(x,y):
    return x**2 + 3 * x * y + y**2

x,y = 1,2
h = 0.0001

df_dx = (f(x + h,y) - f(x,y)) / h
df_dy = (f(x,y + h) - f(x,y)) / h

print("df/dx =", round(df_dx, 2))
print("df/dy =", round(df_dy, 2))

print("Gradient =", [round(df_dx, 2), round(df_dy, 2)])

# OPTIMIZATION → Epoch, Batch, Iteration
# Kitob o'qish misolida tushuntiraman: kitobda 100 bet bor va siz kuniga 10 betdan o'qiysiz.
np.random.seed(42)
#------------- 100 ta uy---------------#
N= 100
x = np.random.rand(N) * 10
y = 2 * x + 1 + np.random.rand(N)

#-------------Sozlamalar---------------#
w,b = 0.0, 0.0
lr = 0.01
epochs = 20
batch_size = 10

iter_per_epoch = int(np.ceil(N / batch_size))
print("Namunalar soni: ",N)
print("Batch size: ", batch_size)
print("Bir epochdagi iteratsiyalar: ", iter_per_epoch)
print("Jami iteratsiyalar: ", epochs * iter_per_epoch)

iteratsiya = 0

for epoch in range(epochs):
    # 1. Har epoch boshida ma'lumotlarni aralashtiramiz
    indekslar = np.random.permutation(N)
    x_aral = x[indekslar]
    y_aral = y[indekslar]

    # 2. Ma'lumotni batchlarga bo'lib, har biri bilan bitta qadam
    for boshi in range(0, N, batch_size):
        x_batch = x_aral[boshi: boshi + batch_size]
        y_batch = y_aral[boshi: boshi + batch_size]

        y_hat = w * x_batch + b
        xato = y_hat - y_batch

        dw = 2 * np.mean(xato * x_batch)
        db = 2 * np.mean(xato)

        w = w - lr * dw
        b = b - lr * db
        iteratsiya+=1

    # epoch oxirida butun ma'lumotdagi loss
    loss = np.mean((w * x + b - y) ** 2)
    if epoch < 3 or (epoch + 1) % 5 == 0:
        print(f"epoch {epoch+1:2d} | iteratsiyalar: {iteratsiya:3d} | w = {w:.3f} | b = {b:.3f} | loss = {loss:.4f}")
print(f"\nTopilgan: w = {w:.3f}, b = {b:.3f}  (haqiqiy: w = 2, b = 1)")