import random
import math
import matplotlib.pyplot as plt

def rasb(lamb, n, N):
    count_suc = []
    s_suc = []
    
    for i in range(N):
        p = min(lamb/n, 1)
        suc_or_n = []
        
        for y in range(n):
            succes = random.random() 
            if succes <= p:
                suc_or_n.append(1)
            else:
                suc_or_n.append(0) 
        
        count_suc.append(sum(suc_or_n))
        
        r = -1
        for y in range(n):
            if r == -1 and suc_or_n[y] == 1:
                r = y 
            elif suc_or_n[y] == 1:
                s_suc.append((y - r) / n)
                r = y
    
    return count_suc, s_suc

def poisson_process(lambd, N):
    all_distances = []
    all_counts = []  # Добавляем сбор количества событий
    
    for _ in range(N):
        X = 0
        L = math.exp(-lambd)
        p = 1.0
        while p > L:
            X += 1
            p *= random.random()
        X -= 1
        
        all_counts.append(X)  # Сохраняем количество событий
        
        if X > 0:
            points = sorted([random.random() for _ in range(X)])
            for i in range(1, len(points)):
                distance = points[i] - points[i-1]
                all_distances.append(distance)
    
    return all_distances, all_counts  # Возвращаем и расстояния и количества
    
def my_process(lambd, N):
    count_suc = []
    for _ in range(N):
        count_s = 0
        current_time = 0
        #Первый успех
        U = random.random()
        delta_t  = -math.log(1 - U)/lambd
        current_time += delta_t
        while(current_time <= 1):
            count_s += 1
            U = random.random()
            delta_t  = -math.log(1 - U)/lambd
            current_time+=delta_t
        count_suc.append(count_s)   
    return count_suc

def compare_processes(lambd_poisson, n, N, lambd_bernoulli):
    distances_poisson, counts_poisson = poisson_process(lambd_poisson, N)
    
    count_suc, distances_bernoulli = rasb(lambd_bernoulli, n, N)
    counts_my_process = my_process(lambd_bernoulli, N)
    
    # Создаем фигуру с 4 subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    def plot_histogram(ax, data, title, color, lambd_theoretical=None, is_count=False):
        # Единый подход через правило Стёрджеса для всех данных
        m = math.ceil(1 + math.log2(len(data)))
        m = max(m, 5)
        
        data_min = min(data)
        data_max = max(data)
        delta = (data_max - data_min) / m
        
        bins = [data_min + i * delta for i in range(m + 1)]
        counts = [0] * m
        for value in data:
            bin_index = min(int((value - data_min) / delta), m - 1)
            counts[bin_index] += 1
        
        heights = [count / (len(data) * delta) for count in counts]
        
        ax.bar(bins[:-1], heights, width=delta, alpha=0.7, 
               color=color, edgecolor='black', align='edge')
        
        ax.set_xlabel('Расстояние' if not is_count else 'Количество событий')
        ax.set_ylabel('Плотность вероятности')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        if is_count and lambd_theoretical is not None:
            ax.legend()
    
    # Верхний ряд: гистограммы расстояний
    plot_histogram(ax1, distances_poisson, 
                   f'Процесс Пуассона - расстояния\nλ={lambd_poisson}',
                   'lightblue', lambd_poisson)
    
    plot_histogram(ax2, distances_bernoulli, 
                   f'Исходный алгоритм - расстояния\nλ={lambd_bernoulli}',
                   'lightgreen', lambd_bernoulli)
    
    # Нижний ряд: гистограммы количества событий (теперь тоже через Стёрджеса)
    plot_histogram(ax3, counts_poisson, 
                   f'Процесс Пуассона - количество событий\nλ={lambd_poisson}',
                   'lightcoral', lambd_poisson, is_count=True)
    
    plot_histogram(ax4, counts_my_process, 
                   f'Мой алгоритм - количество событий\nλ={lambd_bernoulli}',
                   'lightgoldenrodyellow', lambd_bernoulli, is_count=True)
    
    plt.tight_layout()
    plt.show()
    
    # Вывод статистики
    print(f"Статистика по количеству событий (N={N} испытаний):")
    print(f"Процесс Пуассона: среднее = {sum(counts_poisson)/len(counts_poisson):.2f}, теоретическое = {lambd_poisson:.2f}")
    print(f"Мой алгоритм: среднее = {sum(counts_my_process)/len(counts_my_process):.2f}, теоретическое = {lambd_bernoulli:.2f}")
    print(f"Исходный алгоритм: среднее = {sum(count_suc)/len(count_suc):.2f}, теоретическое = {lambd_bernoulli:.2f}")
    
    return distances_poisson, distances_bernoulli

lambd = 3.0
n = 100
N = 1000

distances_poisson, distances_bernoulli = compare_processes(lambd, n, N, lambd)