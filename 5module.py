import random
import math
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

def standart_otkl(X):
    X2 = np.array(X)
    sr = X2.mean()
    X2 = X2 - sr
    X2 = X2**2
    disp = X2.mean()
    standart_otk = math.sqrt(disp)
    return standart_otk

def assimetria(X):
    X2 = np.array(X)
    sr = X2.mean()
    X2 = X2 - sr
    X2 = X2**3
    sr2 = X2.mean()
    assim = sr2/((standart_otkl(X))**3)
    return assim

def ecscess(X):
    X2 = np.array(X)
    sr = X2.mean()
    X2 = X2 - sr
    X3 = X2**4
    sr3 = X3.mean()
    disp = standart_otkl(X)**2
    ecs = (sr3/(disp**2))-3
    return ecs

def bernuli(p):
    Y = random.random()
    if Y < p:
        return 1
    else:
        return 0
    
def bunom(n, p):
    count = 0
    for i in range(n):
        if bernuli(p) == 1:
            count += 1
    return count

def geom(p):
    count = 0
    while bernuli(p) != 1:
        count += 1
    count += 1
    return count 

def pokas(a):
    Y = random.random()
    X = -math.log(Y) / a
    return X 

def puasson(L):
    summ = 0
    count = 0
    while summ <= 1:
        T = pokas(L)
        summ += T
        count += 1
    return count - 1 

def ravn(a, b):
    Y = random.random()
    X = a + (b - a) * Y
    return X

def laplas(a):
    Z = pokas(1)
    ver = bernuli(0.5)
    S = 1 if ver == 1 else -1
    X = S * (Z / a)
    return X

def normal(a, o):
    u1 = random.random()
    u2 = random.random()
    z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    z1 = math.sqrt(-2.0 * math.log(u1)) * math.sin(2.0 * math.pi * u2)
    X1 = a + o * z0
    X2 = a + o * z1
    return X1, X2

def koshi():
    Y = random.random()
    X = math.tan(math.pi * (Y - 0.5))
    return X

def yadro():
    C = 4/35
    M = (0.6**1.5 * (0.6 - 1)) / C
    
    while True:
        T = random.random()
        U = random.uniform(0, M)
        g_T = (T**1.5 * (T - 1)) / C
        if U < g_T:
            return T


def plot_distributions():
    """Построение гистограмм для всех распределений"""

    normal_samples = []
    for _ in range(5000):
        z1, z2 = normal(0,1)
        normal_samples.extend([z1, z2])

    distributions = [
        ("Бернулли p=0.3", [bernuli(0.3) for _ in range(10000)], 'discrete'),
        ("Биномиальное n=10,p=0.3", [bunom(10, 0.3) for _ in range(10000)], 'discrete'),
        ("Геометрическое p=0.3", [geom(0.3) for _ in range(10000)], 'discrete'),
        ("Пуассона λ=3", [puasson(3) for _ in range(10000)], 'discrete'),
        ("Равномерное [0,1]", [ravn(0, 1) for _ in range(10000)], 'continuous'),
        ("Показательное α=1", [pokas(1) for _ in range(10000)], 'continuous'),
        ("Лапласа α=1", [laplas(1) for _ in range(10000)], 'continuous'),
        ("Нормальное μ=0,σ²=1", normal_samples, 'continuous'),
        ("Коши", [koshi() for _ in range(10000)], 'continuous'),
        ("Степенное", [yadro() for _ in range(10000)], 'continuous')
    ]
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i, (name, samples, dist_type) in enumerate(distributions):
        axes[i].hist(samples, bins=50, density=True, alpha=0.7, color='skyblue')
        axes[i].set_title(name)
        axes[i].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def investigate_distributions():
    """Исследование асимметрии и эксцесса"""
    n_samples = 10000
    results = {}
    
    # Создаем единый список с одинаковой структурой
    distributions = [
        ("Бернулли p=0.3", [bernuli(0.3) for _ in range(n_samples)]),
        ("Биномиальное n=10,p=0.3", [bunom(10, 0.3) for _ in range(n_samples)]),
        ("Геометрическое p=0.3", [geom(0.3) for _ in range(n_samples)]),
        ("Пуассона λ=3", [puasson(3) for _ in range(n_samples)]),
        ("Равномерное [0,1]", [ravn(0, 1) for _ in range(n_samples)]),
        ("Показательное α=1", [pokas(1) for _ in range(n_samples)]),
        ("Лапласа α=1", [laplas(1) for _ in range(n_samples)]),
        ("Нормальное μ=0,σ²=1", [normal(0, 1) for _ in range(n_samples)]),
        ("Коши", [koshi() for _ in range(n_samples)]),
        ("Степенное", [yadro() for _ in range(n_samples)]),
        ("Gamma(2,2)", np.random.gamma(2, 2, n_samples)),
        ("Gamma(5,1)", np.random.gamma(5, 1, n_samples)),
        ("Beta(2,2)", np.random.beta(2, 2, n_samples)),
        ("Beta(2,5)", np.random.beta(2, 5, n_samples))
    ]
    
    for name, samples in distributions:
        skew = assimetria(samples)
        kurt = ecscess(samples)
        results[name] = (skew, kurt)
        print(f"{name}: асимметрия={skew:.3f}, эксцесс={kurt:.3f}")
    
    # Визуализация
    names = list(results.keys())
    skews = [results[name][0] for name in names]
    kurts = [results[name][1] for name in names]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    ax1.barh(names, skews, color='skyblue')
    ax1.axvline(0, color='red', linestyle='--', alpha=0.7)
    ax1.set_xlabel('Выборочная асимметрия')
    ax1.set_title('Асимметрия распределений')
    
    ax2.barh(names, kurts, color='lightcoral')
    ax2.axvline(0, color='red', linestyle='--', alpha=0.7)
    ax2.set_xlabel('Выборочный эксцесс')
    ax2.set_title('Эксцесс распределений')
    
    plt.tight_layout()
    plt.show()
    
    return results

def cpt(distribution_name, distribution_func=None):
    """
    Проверка Центральной Предельной Теоремы для заданного распределения
    
    Parameters:
    distribution_name: str - название распределения
    distribution_func: callable - функция генерации случайной величины
    """
    n = int(input("Введите количество слагаемых в сумме (n): "))
    N = int(input("Введите объем итоговой выборки (N): "))
    
    if distribution_func is None:
        distribution_func = lambda: puasson(3)
    
    Ni = []
    
    # Вычисляем теоретические моменты на основе большой выборки
    large_sample = [distribution_func() for _ in range(10000)]
    E_xi = np.mean(large_sample)  # Математическое ожидание
    D_xi = np.var(large_sample)   # Дисперсия
    
    for i in range(N):
        # Генерируем выборку объема n
        samples = [distribution_func() for _ in range(n)]
        
        # Вычисляем нормированную сумму
        S = sum(samples)
        ni = (S - n * E_xi) / math.sqrt(n * D_xi)
        Ni.append(ni)
    
    # Вычисляем статистики
    mean_val = np.mean(Ni)
    std_val = np.std(Ni)
    skew_val = assimetria(Ni)
    kurt_val = ecscess(Ni)
    
    print(f"\nСтатистики для {distribution_name}:")
    print(f"Среднее: {mean_val:.4f} (ожидается ~0)")
    print(f"Стандартное отклонение: {std_val:.4f} (ожидается ~1)")
    print(f"Асимметрия: {skew_val:.4f} (ожидается ~0)")
    print(f"Эксцесс: {kurt_val:.4f} (ожидается ~0)")
    
    # Визуализация
    plt.figure(figsize=(12, 8))
    
    # Гистограмма
    plt.hist(Ni, bins=50, density=True, alpha=0.7, color='lightblue', 
             label='Выборочное распределение')
    
    # Теоретическая нормальная кривая
    x = np.linspace(-4, 4, 1000)
    plt.plot(x, stats.norm.pdf(x), 'r-', linewidth=2, label='N(0,1)')
    
    plt.xlabel('x')
    plt.ylabel('Плотность вероятности')
    plt.title(f'ЦПТ: {distribution_name} (n={n}, N={N})\n'
              f'Среднее={mean_val:.3f}, Ст.откл.={std_val:.3f}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    return Ni, mean_val, std_val, skew_val, kurt_val


def convergence_demo():
    """Демонстрация влияния n на сходимость для разных распределений"""
    
    # Определяем тестовые распределения
    distributions = [
        ("Равномерное [0,1]", lambda: ravn(0, 1), 0.5, 1/12),
        ("Показательное α=1", lambda: pokas(1), 1.0, 1.0),
        ("Бернулли p=0.3", lambda: bernuli(0.3), 0.3, 0.3*0.7),
        ("Пуассон λ=3", lambda: puasson(3), 3.0, 3.0)
    ]
    
    n_values = [2, 5, 10, 30, 100]
    N = 5000
    
    for dist_name, dist_func, E_theory, D_theory in distributions:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        # Вычисляем эмпирические моменты для сравнения
        empirical_sample = [dist_func() for _ in range(10000)]
        E_empirical = np.mean(empirical_sample)
        D_empirical = np.var(empirical_sample)
        
        print(f"\n{dist_name}:")
        print(f"  Теоретические: E={E_theory:.3f}, D={D_theory:.3f}")
        print(f"  Эмпирические:  E={E_empirical:.3f}, D={D_empirical:.3f}")
        
        # Используем эмпирические моменты для лучшей точности
        E_xi, D_xi = E_empirical, D_empirical
        
        for i, n in enumerate(n_values):
            eta_values = []
            for _ in range(N):
                xi_sum = sum(dist_func() for _ in range(n))
                eta_values.append((xi_sum - n * E_xi) / math.sqrt(n * D_xi))
            
            # Гистограмма
            axes[i].hist(eta_values, bins=30, density=True, alpha=0.7, 
                        color='skyblue', label='Выборка')
            
            # Нормальное распределение для сравнения
            x = np.linspace(-4, 4, 1000)
            axes[i].plot(x, stats.norm.pdf(x), 'r-', linewidth=2, label='N(0,1)')
            
            # Статистики для подграфика
            mean_n = np.mean(eta_values)
            std_n = np.std(eta_values)
            axes[i].set_title(f'n = {n}\nμ={mean_n:.3f}, σ={std_n:.3f}')
            axes[i].grid(alpha=0.3)
            axes[i].legend()
        
        # Убираем лишний subplot
        if len(n_values) < len(axes):
            axes[-1].set_visible(False)
        
        plt.suptitle(f'Сходимость к нормальному распределению: {dist_name}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()


# Обновленный вызов в main
if __name__ == "__main__":
    print("ЗАДАНИЕ 1: Генерация распределений")
    plot_distributions()
    
    print("\nЗАДАНИЕ 2: Исследование асимметрии и эксцесса")
    investigate_distributions()
    
    print("\nЗАДАНИЕ 3: Проверка ЦПТ")
    
    # Демонстрация для разных распределений с передачей функций
    distributions = [
        ("Бернулли(0.3)", lambda: bernuli(0.3)),
        ("Показательное(1)", lambda: pokas(1)),
        ("Равномерное(0,1)", lambda: ravn(0, 1)),
        ("Пуассон(3)", lambda: puasson(3))
    ]
    
    for dist_name, dist_func in distributions:
        cpt(dist_name, dist_func)
    
    convergence_demo()