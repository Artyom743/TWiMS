import matplotlib.pyplot as plt
import numpy as np
import random

def MAD(x):
    median = np.median(x)
    otkl = np.array([])
    otkl = np.abs(x - median)
    return np.median(otkl)

def dispers(x):
    mean = x.mean()
    otkl = np.array([])
    otkl = (x - mean)**2
    return otkl.mean()

X = np.random.normal(scale = 2, size=10000)
X_Mad = MAD(X)
X_dispers = dispers(X)
MADs = []
disperss = []
for i in range(1000):
    indexes = [random.randint(0,9999) for y in range(10000)]
    new_X = X[indexes]
    MADs.append(float(MAD(new_X)))
    disperss.append(float(dispers(new_X))) 

sort_MADS = sorted(MADs)
sort_disperss = sorted(disperss)
lower_idx = 25 
upper_idx = 975 
ci_mad_lower = sort_MADS[lower_idx]
ci_mad_upper = sort_MADS[upper_idx]
ci_dispers_lower = sort_disperss[lower_idx]
ci_dispers_upper = sort_disperss[upper_idx]

print("MAD: ",X_Mad)
print("Границы: [",ci_mad_lower,":",ci_mad_upper,"]")
print("Дисперсия: ", X_dispers)
print("Границы: [",ci_dispers_lower,":",ci_dispers_upper,"]")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(MADs, bins=30, alpha=0.7, color='skyblue')
plt.axvline(ci_mad_lower, color='red', linestyle='--', label='Границы ДИ')
plt.axvline(ci_mad_upper, color='red', linestyle='--')
plt.axvline(X_Mad, color='black', linewidth=2, label='Исходное MAD')
plt.title('Бутстрап-распределение MAD')
plt.legend()

plt.subplot(1, 2, 2)
plt.hist(disperss, bins=30, alpha=0.7, color='lightcoral')
plt.axvline(ci_dispers_lower, color='red', linestyle='--', label='Границы ДИ')
plt.axvline(ci_dispers_upper, color='red', linestyle='--')
plt.axvline(X_dispers, color='black', linewidth=2, label='Исходная дисперсия')
plt.title('Бутстрап-распределение дисперсии')
plt.legend()

plt.tight_layout()
plt.show()








