import random

u = 0
for i in range(1000000):
    t = random.randint(0,1) 
    if t == 1:
        u+=1
print(u/1000000)

    
