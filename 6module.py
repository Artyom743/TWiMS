import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist
from scipy.stats import norm

data = pd.read_csv("House-Prices.csv")
df = pd.DataFrame(data)

# Обработка пропусков в числовых колонках перед преобразованиями
df['n_hos_beds'] = pd.to_numeric(df['n_hos_beds'], errors='coerce')
df['n_hos_beds'] = df['n_hos_beds'].fillna(df['n_hos_beds'].mean())

for i in df.columns:
    if(i == "airport" or i == "bus_ter"):
        df[i] = df[i].map(lambda s: 1 if s == 'YES' else 0)
    if(i == "waterbody"):
        df[i] = df[i].fillna(df[i].value_counts().index[0])
        one = pd.get_dummies(df[i], prefix='waterbody')
        df = df.drop(i, axis = 1)
        df = pd.concat([df, one], axis = 1)

# Убедимся, что все колонки числовые
for col in df.columns:
    if df[col].dtype == 'object':
        try:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        except:
            pass

corr_matrix = df.corr()
cols_corr = set()

# Проходим по матрице корреляции
for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) > 0.9:
            colname = corr_matrix.columns[i]
            cols_corr.add(colname)

df = df.drop(columns=cols_corr)
df.index = [i for i in range(df.shape[0])]

# Преобразования признаков (логарифм, квадратный корень) для улучшения связи с целевой переменной.
target = 'price'

corr_with_target = df.corr()[target].abs().sort_values(ascending=False)
print("Корреляция признаков с целевой переменной:")
print(corr_with_target)

def check_transform_improvement(df, feature, target):
    """
    Проверяет, улучшает ли преобразование корреляцию с целевой переменной
    """
    original_corr = df[feature].corr(df[target])
    best_corr = original_corr
    best_transform = None
    best_values = df[feature].copy()
    
    # Логарифмирование (только для положительных значений)
    if (df[feature] > 0).all():
        log_values = np.log1p(df[feature])
        log_corr = log_values.corr(df[target])
        if abs(log_corr) > abs(best_corr):
            best_corr = log_corr
            best_transform = 'log'
            best_values = log_values
    
    # Квадратный корень
    if (df[feature] >= 0).all():
        sqrt_values = np.sqrt(df[feature])
        sqrt_corr = sqrt_values.corr(df[target])
        if abs(sqrt_corr) > abs(best_corr):
            best_corr = sqrt_corr
            best_transform = 'sqrt'
            best_values = sqrt_values
    
    # Квадрат
    square_values = (df[feature] ** 2)
    square_corr = square_values.corr(df[target])
    if abs(square_corr) > abs(best_corr):
        best_corr = square_corr
        best_transform = 'square'
        best_values = square_values
    
    if best_transform is not None:
        df[feature] = best_values
    
    return df

for feature in df.columns:
    if feature != target and df[feature].dtype != bool and df[feature].dtype != 'object':
       df = check_transform_improvement(df, feature, target)

# Линейная регрессия
def linear_regression(X_vars, df, target):
    # Убедимся, что все данные числовые
    X_data = df[X_vars].values
    y = df[target].values
    
    # Проверяем и конвертируем типы данных
    if X_data.dtype == object:
        X_data = X_data.astype(float)
    
    X = np.column_stack([np.ones(len(df)), X_data])
    y = y.astype(float)
    
    beta_hat = np.linalg.pinv(X.T @ X) @ X.T @ y
    y_pred = X @ beta_hat
    errors = y - y_pred
    sigma_squared_hat = np.sum(errors ** 2) / (len(y) - len(X_vars) - 1)
    
    return beta_hat, y_pred, errors, sigma_squared_hat


# Тест на значимость коэффициентов
def significance_test(beta_hat, sigma_squared_hat, X_matrix, feature_index):
    cov = sigma_squared_hat * np.linalg.inv(X_matrix.T @ X_matrix)
    var = cov[feature_index, feature_index]
    std = np.sqrt(var)
    standardized = beta_hat[feature_index] / std
    p_value = 2 * (1 - norm.cdf(abs(standardized)))
    return var, standardized, p_value

def backward_elimination(df, target='price', p_thresh=0.05):
    X_vars = [c for c in df.columns if c != target]
    while True:
        beta, _, _, sigma2 = linear_regression(X_vars, df, target)
        X = np.column_stack([np.ones(len(df)), df[X_vars].values.astype(float)])
        
        p_vals = []
        
        for i in range(1, len(beta)):
            cov = sigma2 * np.linalg.inv(X.T @ X)
            se = np.sqrt(cov[i, i])
            p = 2 * (1 - norm.cdf(abs(beta[i] / se)))
            p_vals.append(p)
        
        if (len(p_vals) > 0 and all(p < p_thresh for p in p_vals)) or len(X_vars) == 1:
            break
        
        max_idx = np.argmax(p_vals)
        removed_var = X_vars[max_idx]
        X_vars.pop(max_idx)
        print(f"Удалена переменная: {removed_var} (p-value: {p_vals[max_idx]:.4f})")
    return X_vars

def bayesian_analysis(df, sold_col='Sold', prior_mean=0.5, prior_std=0.1):
    groups = [c for c in df.columns if 'waterbody_' in c]
    prior_mean = max(0.01, min(0.99, prior_mean))
    prior_var = prior_std ** 2
    if prior_var > 0:
        a_plus_b = (prior_mean * (1 - prior_mean) / prior_var) - 1
        a = prior_mean * a_plus_b
        b = (1 - prior_mean) * a_plus_b
    else:
        a = prior_mean * 100
        b = (1 - prior_mean) * 100
    
    a, b = max(1, a), max(1, b)
    results = {}
    for i, g in enumerate(groups):
        data = df[df[g] == 1]
        if len(data) > 0:
            s = data[sold_col].sum()
            f = len(data) - s
            
            a_post = a + s
            b_post = b + f
            
            mean_post = a_post / (a_post + b_post)
            std_post = np.sqrt(a_post * b_post / ((a_post + b_post) ** 2 * (a_post + b_post + 1)))
            
            results[g] = {
                'prior': (a, b),
                'posterior': (a_post, b_post),
                'mean': mean_post,
                'std': std_post,
                'successes': s,
                'failures': f,
                'total': len(data)
            }
    a_seq = a
    b_seq = b
    ordered_groups = []
    if 'waterbody_None' in groups:
        ordered_groups.append('waterbody_None')
    if 'waterbody_River' in groups:
        ordered_groups.append('waterbody_River')
    if 'waterbody_Lake' in groups:
        ordered_groups.append('waterbody_Lake')
    if 'waterbody_Lake and River' in groups:
        ordered_groups.append('waterbody_Lake and River')
    
    # Визуализация
    plt.figure(figsize=(12, 8))
    x = np.linspace(0, 1, 1000)
    
    # Исходный априор
    y_prior = beta_dist.pdf(x, a, b)
    plt.plot(x, y_prior, 'k--', linewidth=2, label=f'Априор: Beta({a:.1f},{b:.1f})')
    
    colors = ['b', 'g', 'r', 'm']
    for idx, g in enumerate(ordered_groups):
        if g in df.columns:
            data = df[df[g] == 1]
            if len(data) > 0:
                s = data[sold_col].sum()
                f = len(data) - s
                # Обновляем параметры
                a_seq += s
                b_seq += f
                # Апостериор после обновления
                y_post = beta_dist.pdf(x, a_seq, b_seq)
                plt.plot(x, y_post, color=colors[idx % len(colors)], 
                        label=f'После {g}: Beta({a_seq:.1f},{b_seq:.1f})')
    
    plt.xlabel('Вероятность продажи (p)')
    plt.ylabel('Плотность вероятности')
    plt.title('Последовательные байесовские обновления для групп waterbody')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    final_mean = a_seq / (a_seq + b_seq)
    final_std = np.sqrt(a_seq * b_seq / ((a_seq + b_seq) ** 2 * (a_seq + b_seq + 1)))
    
    return final_mean, final_std

final_features = backward_elimination(df, target='price')
beta_final, y_pred, errors, sigma2 = linear_regression(final_features, df, 'price')
prior_mean = 0.5  # По умолчанию - нейтральное предположение
prior_std = 0.1   # Умеренная неуверенность 
mean_prob, std_prob = bayesian_analysis(df, 'Sold', prior_mean, prior_std)
print(f"Итоговая вероятность продажи после всех обновлений: {mean_prob:.3f} ± {std_prob:.3f}")

