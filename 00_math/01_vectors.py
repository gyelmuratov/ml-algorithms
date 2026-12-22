import numpy as np
# MLDA vektorlar juda muhim: Masalan modelga kiruvchi featurelar vektor korinishida
a = np.array([2,3])
b = np.array([4,5])

print("a=", a)
print("b=", b)
print("a ning o'lchami:", a.shape)
print("b ning o'lchami:", b.shape)

# 1 dot product 
print((a*b).sum())

# 2 masala (Mean)
# 1 usul
x = [1,3,8,4]

yigindi = 0
for son  in x:
    yigindi = yigindi + son
mean_1 = yigindi / len(x)
print("sikl bilan:", mean_1)

# 2-usul
mean_2 = np.mean(x)
print("np.mean:", mean_2)

# Probabality (Ehtimollik biror hodisaning ro'y berish imkoniyati qanchalik katta ekanini ko'rsatadigan son. U doim 0 va 1 orasida bo'ladi:)
np.random.seed(42)
barcha_holatlar = 6
qulay_holatlar = 1
p_nazariy = qulay_holatlar / barcha_holatlar
print("Nazariy holatlar:", p_nazariy)

# Variance (Dispersiya) sonlar o'rtacha qiymatdan qanchalik uzoqqa tarqalganini o'lchaydi.
# 1. o'rtacha 
x = [2, 4, 6]
mean = sum(x) / len(x)
print("1. O'rtacha: ", mean)

# 2. Har bir sondan o'rtachasini ayiramiz
farqlar = [son - mean for son in x]     # list comprehesion
print("Farqlar: ", farqlar)

# 3. Kvadratga ko'tarish
kvadratlar = [f ** 2 for f in farqlar]
print("Kvadratlar:", kvadratlar)

# 4. Hammasini qo'shish
yigindisi = sum(kvadratlar)

# 5. n ga bo'lish
variance = yigindisi / len(x)
print("Dispersiya:", variance)

# Loss function model bashoratining haqiqiy javobdan qanchalik uzoq ekanini bitta son bilan ko'rsatadi.
# Loss kichik bo'lsa, model yaxshi bashorat qilyapti
# Loss katta bo'lsa, model ko'p adashyapti
# Loss 0 bo'lsa, hamma bashorat aynan to'g'ri
y = np.array([3, 5, 7])         # haqiqiy javoblar
y_hat = np.array([2.5, 5, 8])   # model bashorati

# 1 usul
xatolar = y_hat - y
print("Xatolar:", xatolar)

kvadrati = xatolar**2
print("Kvadrati: ", kvadrati)

mse = kvadrati.mean()
print("MSE: ", mse)

# 2- usul
print("MSE (bir qator):", np.mean((y_hat - y) ** 2))

