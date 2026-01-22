import math
import matplotlib.pyplot as plt
import time

SEED = int(time.time_ns())

def randomi():
    a = 6364136223846793005
    b = 1442695040888963407
    M = 2**64
    global SEED
    SEED = (a*SEED + b)%M
    return (SEED/M)

R = 1 
vse_tocki = 10000
tocki_popadanie = 0
znachenie_pi = []
kolvo_tochek = []
for i in range(vse_tocki):
    x = randomi()
    y = randomi()
    if x**2 + y**2 <= R**2:
        tocki_popadanie+=1
    pi = 4 * tocki_popadanie / (i + 1)
    if i%100 == 0:
        znachenie_pi.append(pi)
        kolvo_tochek.append(i+1)
pi_now = 4 * tocki_popadanie/vse_tocki
print("Попадания:",tocki_popadanie)
print("Текущее значение Пи:",pi_now)
print("Погрешность:", abs(math.pi - pi_now))
plt.figure(figsize=(10, 6))
plt.grid(True, alpha=0.3)
plt.plot(kolvo_tochek,znachenie_pi)
plt.axhline(math.pi, color = 'red', linestyle= '--')
plt.title("Зависимость числа Пи от количества точек")
plt.xlabel("Количество точек")
plt.ylabel("Значение числа Пи")
plt.ylim(3.1, 3.3)
plt.show()