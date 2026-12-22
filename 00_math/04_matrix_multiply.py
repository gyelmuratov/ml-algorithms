import numpy as np

# ML'da qo'llanilishi: neyron qatlami

# Neyron tarmoqning har bir qatlami aynan matritsa ko'paytmasi:

# Masalan, 2 ta kirish va 3 ta neyron bo'lsa:

# x: 2 ta kirish, ya'ni vektor
# W: 3×2 matritsa, har bir qator bitta neyronning og'irliklari
# W · x: (3×2)·(2) = 3 ta son, ya'ni har bir neyron uchun bittadan natija

# 1-usul
A = np.array([[1,2],
              [3,4]])

B = np.array([[5,6],
              [7,8]])
# 1 -usul
C = np.zeros((2,2))
for i in range(2):
    for j in range(2):
        C[i,j] = A[i, :] @ B[:, j]
print("Qo'lda:\n", C)

# 2-usul Numpy
print("A @ B:\n", A @ B)

# LINEAR ALGEBRA → Transponirlash.
# Transponirlash: matritsaning qatorlari ustunga, ustunlari qatorga aylanadi. 
# Matritsani bosh diagonal bo'ylab "ag'darish" deb tasavvur qiling.

# 1-USUL
A = np.array([[1, 2, 3],
              [4, 5, 6]])
print("A:\n", A, "\nshakli", A.shape)
print("A.T:\n", A.T, "\nshakli", A.T.shape)
print("(A.T).T == A:", np.array_equal(A.T.T, A))

# Determinant
M = np.array([[1, 2],
              [3, 4]])
det = np.linalg.det(M)
print("\nDeterminant:", det)

# 1. Matritsani yaratamiz
M = np.array([[1, 2],
              [3, 4]])

# 2. Teskarisini topamiz
M_inv = np.linalg.inv(M)

# 3. Natijani ko'ramiz
print(M_inv)

# Identity matrix (birlik matritsasi)
# Birlik matritsa yaratish
I2 = np.eye(2)
I3 = np.eye(3)
print("I2:\n", I2)
print("I3:\n", I3)

# A*I = A
A = np.array([[1, 2],
              [3, 4]])
print("A@ I2:\n", A @ I2)
print("A @ I2 == A:", np.array_equal(A @ I2, A))

A_inv = np.linalg.inv(A)
print("A @ A_inv:\n", np.round(A @ A_inv, 10))

# LINEAR ALGEBRA → Teskari matritsa (Inverse matrix)
# A matritsaning teskarisi A⁻¹ shunday matritsaki, ularni ko'paytirsak birlik matritsa chiqadi:

A = np.array([[4, 7],
              [2, 6]])

# determinant
det = np.linalg.det(A)
print("Determinant:", round(det, 4))

# Teskari matritsa
A_inver = np.linalg.inv(A)
print("A Teskarisi:\n", A_inver)

# Tekshiruv: A @ A_inver = I
print("A @ A_inver:\n", np.round(A @ A_inver, 10))

# Linear Algebraning ML da qo'llanishi: Ko'pincha ma'lumotlar vektor ko'rinishida ifodalanadi.
# Masalan uy narxi: y = w * x + b
# Bitta uy narxi:
w = np.array([0.5,    10,   1])
b = 20
x = np.array([80, 3, 5])
print("Shakli:", x.shape)

# Skalyar ko'paytma
y = w @ x + b
print("Narxi: ", y)

# 3 yoki undan ko'p bolsa Matritsa ko'rinshida bo'ladi.

X = np.array([[ 80, 3, 5],          
              [120, 4, 9],          
              [ 50, 2, 1]])   
print("Shakli: ", X.shape)    
y_hat = X @ w + b
print("Narxlar: ", y_hat)  