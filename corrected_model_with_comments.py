"""
МОДЕЛЬ ИСПАРЕНИЯ КАПЛИ ВОДЫ НА РАСТЕНИИ
Полная версия с исправленным уравнением влажности
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ============================================================
# ФИЗИЧЕСКИЕ ПАРАМЕТРЫ МОДЕЛИ
# ============================================================

params = {
    # Диффузия водяного пара [м²/с]
    "Df": 2.5e-5,

    # Молярная масса воды [кг/моль]
    "Mw": 0.018,

    # Плотность воды [кг/м³]
    "rho_w": 1000.0,

    # Плотность воздуха [кг/м³]
    "rho_air": 1.2,

    # Газовая постоянная [Дж/(моль·К)]
    "Rg": 8.314,

    # Температура воздуха [K]
    "T_inf": 298.15,

    # Влажность воздуха
    "phi_inf": 0.50,

    # Поверхностное натяжение [Н/м]
    "sigma": 0.072,

    # Коэффициент поглощения солнечного излучения
    "alpha": 0.8,

    # Интенсивность солнечного излучения [Вт/м²]
    "I": 600.0,

    # Коэффициент теплоотдачи [Вт/(м²·К)] — ИСПРАВЛЕНО
    "h": 15.0,

    # Теплоёмкость воды [Дж/(кг·К)]
    "cw": 4186.0,

    # Теплота испарения [Дж/кг]
    "L": 2.45e6,

    # Объём пограничного слоя [м³]
    "V_BL": 2e-5,

    # Время вентиляции [с]
    "tau": 5.0,

    # Число Шервуда
    "Sh": 2.0
}

# ============================================================
# НАЧАЛЬНЫЕ УСЛОВИЯ
# ============================================================

R0 = 1.0e-3      # 1 мм
T0 = 298.15      # K (25°C)
phi0 = 0.50

y0 = [R0, T0, phi0]


# ============================================================
# ДАВЛЕНИЕ НАСЫЩЕННОГО ПАРА (Магнус)
# ============================================================

def p_sat(T):
    """Формула Магнуса для p_sat(T)"""
    T_c = T - 273.15
    return 610.94 * np.exp((17.625 * T_c) / (T_c + 243.04))


# ============================================================
# СИСТЕМА ОДУ
# ============================================================

def model(t, y, params):
    """
    dy/dt = [dR/dt, dT/dt, dφ/dt]
    """
    R, T, phi = y
    R = max(R, 1e-9)

    # Параметры
    Df = params["Df"]
    Mw = params["Mw"]
    rho_w = params["rho_w"]
    rho_air = params["rho_air"]
    Rg = params["Rg"]
    T_inf = params["T_inf"]
    phi_inf = params["phi_inf"]
    sigma = params["sigma"]
    alpha = params["alpha"]
    I = params["I"]
    h = params["h"]
    cw = params["cw"]
    L = params["L"]
    V_BL = params["V_BL"]
    tau = params["tau"]
    Sh = params["Sh"]

    # Давления
    psat_drop = p_sat(T)
    kelvin = np.exp(2 * sigma * Mw / (rho_w * Rg * T * R))
    p_drop = psat_drop * kelvin
    p_air = phi * p_sat(T_inf)
    delta_p = max(p_drop - p_air, 0)

    # ========== УРАВНЕНИЕ РАДИУСА ==========
    dRdt = -(Sh * Df * Mw * delta_p) / (rho_w * Rg * T_inf * R)

    # ========== УРАВНЕНИЕ ТЕМПЕРАТУРЫ ==========
    # dT/dt = (3/(ρ_w·c_w·R)) × [α·I/4 - h(T-T_∞) + L·ρ_w·dR/dt]
    # Плюс перед последним членом правильный, потому что dR/dt < 0

    dTdt = (3 / (rho_w * cw * R)) * (
        alpha * I / 4
        - h * (T - T_inf)
        + L * rho_w * dRdt
    )

    # ========== УРАВНЕНИЕ ВЛАЖНОСТИ (ИСПРАВЛЕННОЕ) ==========
    # dφ/dt = (Sh·D_f·M_w·ΔP) / (ρ_air·V_BL·R_g·T_∞) - (φ - φ_∞)/τ

    evaporation_source = (Sh * Df * Mw * delta_p) / (rho_air * V_BL * Rg * T_inf)
    ventilation = (phi - phi_inf) / tau
    dphidt = evaporation_source - ventilation

    # Граничные условия для влажности
    if phi >= 1.0 and dphidt > 0:
        dphidt = 0
    if phi <= 0.0 and dphidt < 0:
        dphidt = 0

    return [dRdt, dTdt, dphidt]


# ============================================================
# СОБЫТИЕ: ПОЛНОЕ ИСПАРЕНИЕ
# ============================================================

def evaporation_event(t, y):
    return y[0] - 1e-6

evaporation_event.terminal = True
evaporation_event.direction = -1


# ============================================================
# РЕШЕНИЕ СИСТЕМЫ
# ============================================================

print("=" * 70)
print("МОДЕЛЬ ИСПАРЕНИЯ КАПЛИ ВОДЫ")
print("=" * 70)
print(f"\nНачальные условия:")
print(f"  R₀ = {R0*1e6:.1f} мкм")
print(f"  T₀ = {T0-273.15:.1f}°C")
print(f"  φ₀ = {phi0:.2f}")
print(f"\nОкружающая среда:")
print(f"  T_∞ = {params['T_inf']-273.15:.1f}°C")
print(f"  φ_∞ = {params['phi_inf']:.2f}")
print(f"  I = {params['I']:.0f} Вт/м²")
print(f"\nМетод: Radau (rtol=1e-6, atol=1e-9)")
print("-" * 70)

solution = solve_ivp(
    fun=lambda t, y: model(t, y, params),
    t_span=(0, 100000),
    y0=y0,
    method='Radau',
    rtol=1e-6,
    atol=1e-9,
    events=evaporation_event
)

t = solution.t
R = solution.y[0]
T = solution.y[1]
phi = solution.y[2]

# Время испарения
if len(solution.t_events[0]) > 0:
    evap_time = solution.t_events[0][0]
    print(f"\n✓ Время полного испарения: {evap_time:.1f} с ({evap_time/60:.2f} мин)")
else:
    evap_time = t[-1]
    print(f"\n✗ Капля полностью не испарилась за {t[-1]:.1f} с")

print("=" * 70)

# ============================================================
# ГРАФИК 1: ОТДЕЛЬНО R(t)
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(t, R*1e6, linewidth=2.5, color='#1f77b4')
ax.set_xlabel('Время, с', fontsize=12)
ax.set_ylabel('Радиус капли, мкм', fontsize=12)
ax.set_title('Изменение радиуса капли', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('01_radius.png', dpi=150, bbox_inches='tight')
print("✓ Сохранён: 01_radius.png")
plt.close()

# ============================================================
# ГРАФИК 2: ОТДЕЛЬНО T(t)
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(t, T-273.15, linewidth=2.5, color='#ff7f0e')
ax.axhline(y=params['T_inf']-273.15, color='gray', linestyle='--', alpha=0.5, label='T_∞')
ax.set_xlabel('Время, с', fontsize=12)
ax.set_ylabel('Температура, °C', fontsize=12)
ax.set_title('Изменение температуры капли', fontsize=13, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('02_temperature.png', dpi=150, bbox_inches='tight')
print("✓ Сохранён: 02_temperature.png")
plt.close()

# ============================================================
# ГРАФИК 3: ОТДЕЛЬНО φ(t)
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(t, phi, linewidth=2.5, color='#2ca02c')
ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='Насыщение')
ax.axhline(y=params['phi_inf'], color='gray', linestyle='--', alpha=0.5, label='φ_∞')
ax.set_xlabel('Время, с', fontsize=12)
ax.set_ylabel('Относительная влажность', fontsize=12)
ax.set_title('Влажность пограничного слоя', fontsize=13, fontweight='bold')
ax.set_ylim([0, 1.1])
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('03_humidity.png', dpi=150, bbox_inches='tight')
print("✓ Сохранён: 03_humidity.png")
plt.close()

# ============================================================
# ГРАФИК 4: D²-LAW ВЕРИФИКАЦИЯ
# ============================================================

R2 = R**2

# Линейная аппроксимация
coeff = np.polyfit(t, R2, 1)
R2_fit = np.polyval(coeff, t)

# Коэффициент R²
SS_res = np.sum((R2 - R2_fit)**2)
SS_tot = np.sum((R2 - np.mean(R2))**2)
R2_coeff = 1 - SS_res / SS_tot

fig, ax = plt.subplots(figsize=(11, 7))
ax.plot(t, R2*1e12, linewidth=2.5, label='Численное решение', color='#d62728', marker='o', markersize=3, markevery=max(1, len(t)//30))
ax.plot(t, R2_fit*1e12, '--', linewidth=2, label='D²-law (линейная аппроксимация)', color='#1f77b4')
ax.set_xlabel('Время, с', fontsize=12)
ax.set_ylabel('R², мкм²', fontsize=12)
ax.set_title(f'Проверка закона D²-law (R² = {R2_coeff:.6f})', fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('04_d2law.png', dpi=150, bbox_inches='tight')
print(f"✓ Сохранён: 04_d2law.png (R² коэффициент = {R2_coeff:.6f})")
plt.close()

print(f"\nФизическая интерпретация:")
if R2_coeff > 0.999:
    print(f"  ✓ Закон D² выполняется (линейность > 0.999)")
elif R2_coeff > 0.99:
    print(f"  ✓ Закон D² выполняется хорошо (линейность > 0.99)")
else:
    print(f"  ⚠ Линейность R² = {R2_coeff:.4f} — проверить параметры")

# ============================================================
# ГРАФИК 5: ПАРАМЕТРИЧЕСКОЕ ИССЛЕДОВАНИЕ (I)
# ============================================================

radiation_values = [0, 200, 400, 600, 800, 1000, 1200]

fig, ax = plt.subplots(figsize=(12, 7))

print(f"\nВлияние интенсивности излучения:")
for I_val in radiation_values:
    params["I"] = I_val

    sol = solve_ivp(
        fun=lambda t, y: model(t, y, params),
        t_span=(0, 10000),
        y0=y0,
        method='Radau',
        rtol=1e-6,
        atol=1e-9,
        events=evaporation_event
    )

    ax.plot(sol.t, sol.y[0]*1e6, linewidth=2.3, label=f'I = {I_val:4d} Вт/м²', marker='', markersize=2)

    if len(sol.t_events[0]) > 0:
        t_evap = sol.t_events[0][0]
        print(f"  I = {I_val:4d} Вт/м²: t_evap = {t_evap:8.1f} с = {t_evap/60:6.2f} мин")
    else:
        print(f"  I = {I_val:4d} Вт/м²: не испарилась за 10000 с")

ax.set_xlabel('Время, с', fontsize=12)
ax.set_ylabel('Радиус капли, мкм', fontsize=12)
ax.set_title('Влияние солнечного излучения на испарение', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='upper right', ncol=2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('05_radiation_study.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Сохранён: 05_radiation_study.png")
plt.close()

# Восстановить исходное значение I
params["I"] = 600.0

# ============================================================
# ИТОГОВАЯ СВОДКА
# ============================================================

print("\n" + "=" * 70)
print("ИТОГИ МОДЕЛИРОВАНИЯ")
print("=" * 70)
print(f"\nПараметры модели:")
print(f"  Диффузия D_f = {params['Df']:.2e} м²/с")
print(f"  Теплоотдача h = {params['h']:.1f} Вт/(м²·К)")
print(f"  Число Шервуда Sh = {params['Sh']:.1f}")
print(f"  Объём пограничного слоя V_BL = {params['V_BL']:.2e} м³")

print(f"\nФизические процессы:")
print(f"  Максимальная температура: T_max = {T.max()-273.15:.2f}°C")
print(f"  Максимальная влажность: φ_max = {phi.max():.3f}")
print(f"  Финальная влажность: φ_fin = {phi[-1]:.3f}")
print(f"  Закон D²-law: R² ≈ линейна (R² = {R2_coeff:.6f})")

print(f"\nГенерированные графики:")
print(f"  01_radius.png         — радиус R(t)")
print(f"  02_temperature.png    — температура T(t)")
print(f"  03_humidity.png       — влажность φ(t)")
print(f"  04_d2law.png          — проверка D²-law")
print(f"  05_radiation_study.png — параметрическое исследование")

print("\n" + "=" * 70)
print("✓ Расчёт завершён успешно!")
print("=" * 70)