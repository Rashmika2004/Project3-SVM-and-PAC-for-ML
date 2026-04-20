import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

np.random.seed(42)

# -----------------------------------------------
# 1. Generate Dataset (15 per class, balanced)
# -----------------------------------------------
def generate_dataset(centers, std, n_train=15, n_test=5, seed=42):
    rng = np.random.RandomState(seed)
    X0_tr = rng.randn(n_train, 2) * std + centers[0]
    X1_tr = rng.randn(n_train, 2) * std + centers[1]
    X0_te = rng.randn(n_test,  2) * std + centers[0]
    X1_te = rng.randn(n_test,  2) * std + centers[1]

    X_train = np.vstack([X0_tr, X1_tr])
    y_train = np.hstack([np.zeros(n_train), np.ones(n_train)])
    X_test  = np.vstack([X0_te, X1_te])
    y_test  = np.hstack([np.zeros(n_test),  np.ones(n_test)])
    return X_train, y_train, X_test, y_test

# Scenario 1: Linearly separable (wide gap between centers, tight clusters)
X1_train, y1_train, X_test, y_test = generate_dataset(
    centers=[[-4, 0], [4, 0]], std=0.8, seed=42
)

# Scenario 2: NOT linearly separable (overlapping clusters, same test set)
X2_train, y2_train, _, _ = generate_dataset(
    centers=[[-1, 0], [1, 0]], std=1.8, seed=99
)

# -----------------------------------------------
# 2. Print Data Points
# -----------------------------------------------
def print_data(X_train, y_train, X_test, y_test, label):
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"\nTraining Data (30 points, 15 per class):")
    print(f"{'Index':<6} {'x1':>8} {'x2':>8} {'Label':>6}")
    print("-" * 32)
    for i, (x, lbl) in enumerate(zip(X_train, y_train)):
        print(f"{i:<6} {x[0]:>8.4f} {x[1]:>8.4f} {int(lbl):>6}")
    print(f"\nTest Data (10 points, 5 per class):")
    print(f"{'Index':<6} {'x1':>8} {'x2':>8} {'Label':>6}")
    print("-" * 32)
    for i, (x, lbl) in enumerate(zip(X_test, y_test)):
        print(f"{i:<6} {x[0]:>8.4f} {x[1]:>8.4f} {int(lbl):>6}")

print_data(X1_train, y1_train, X_test, y_test, "SCENARIO 1 — Linearly Separable")
print_data(X2_train, y2_train, X_test, y_test, "SCENARIO 2 — Not Linearly Separable (same test set)")

# -----------------------------------------------
# 3. Train SVM Models (both LINEAR kernel)
# -----------------------------------------------
# Hard-margin approximation: very large C
svm1 = SVC(kernel='linear', C=1e6)
svm1.fit(X1_train, y1_train)

# Soft-margin: small C allows misclassifications on overlapping data
svm2 = SVC(kernel='linear', C=0.1)
svm2.fit(X2_train, y2_train)

# -----------------------------------------------
# 4. Decision Boundary Equations
# -----------------------------------------------
def print_boundary(model, label):
    w = model.coef_[0]
    b = model.intercept_[0]
    print(f"\nDecision Boundary — {label}:")
    print(f"  {w[0]:.4f}*x1 + {w[1]:.4f}*x2 + {b:.4f} = 0")
    # Solve for x2: x2 = -(w[0]*x1 + b) / w[1]
    if abs(w[1]) > 1e-10:
        print(f"  => x2 = {-w[0]/w[1]:.4f}*x1 + {-b/w[1]:.4f}")

print_boundary(svm1, "Scenario 1 (Separable, Hard Margin)")
print_boundary(svm2, "Scenario 2 (Non-Separable, Soft Margin C=0.1)")

# -----------------------------------------------
# 5. Errors
# -----------------------------------------------
def compute_errors(model, X_train, y_train, X_test, y_test):
    train_err = 1 - accuracy_score(y_train, model.predict(X_train))
    test_err  = 1 - accuracy_score(y_test,  model.predict(X_test))
    return train_err, test_err

e1_tr, e1_te = compute_errors(svm1, X1_train, y1_train, X_test, y_test)
e2_tr, e2_te = compute_errors(svm2, X2_train, y2_train, X_test, y_test)

print("\n--- Classification Errors ---")
print(f"Scenario 1 (Separable)     — Train: {e1_tr:.4f}  |  Test: {e1_te:.4f}")
print(f"Scenario 2 (Non-Separable) — Train: {e2_tr:.4f}  |  Test: {e2_te:.4f}")

# -----------------------------------------------
# 6. Support Vectors
# -----------------------------------------------
print("\n--- Support Vectors ---")
print(f"\nScenario 1 (Separable) — {len(svm1.support_vectors_)} support vectors:")
print(f"{'x1':>10} {'x2':>10} {'Class':>6}")
print("-" * 30)
for sv, idx in zip(svm1.support_vectors_, svm1.support_):
    print(f"{sv[0]:>10.4f} {sv[1]:>10.4f} {int(y1_train[idx]):>6}")

print(f"\nScenario 2 (Non-Separable) — {len(svm2.support_vectors_)} support vectors:")
print(f"{'x1':>10} {'x2':>10} {'Class':>6}")
print("-" * 30)
for sv, idx in zip(svm2.support_vectors_, svm2.support_):
    print(f"{sv[0]:>10.4f} {sv[1]:>10.4f} {int(y2_train[idx]):>6}")

# -----------------------------------------------
# 7. Plotting
# -----------------------------------------------
def plot_svm(model, X_train, y_train, X_test, y_test, title, train_err, test_err):
    fig, ax = plt.subplots(figsize=(7, 5))

    # Training points
    ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1],
               c='steelblue', marker='o', label='Train Class 0', s=50)
    ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1],
               c='tomato', marker='o', label='Train Class 1', s=50)

    # Test points
    ax.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1],
               c='steelblue', marker='^', label='Test Class 0', s=80, edgecolors='black')
    ax.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1],
               c='tomato', marker='^', label='Test Class 1', s=80, edgecolors='black')

    # Support vectors
    ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
               s=160, facecolors='none', edgecolors='black', linewidths=2,
               label='Support Vectors')

    # Decision boundary and margins
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xx = np.linspace(xlim[0] - 1, xlim[1] + 1, 200)
    yy = np.linspace(ylim[0] - 1, ylim[1] + 1, 200)
    XX, YY = np.meshgrid(xx, yy)
    Z = model.decision_function(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape)
    ax.contour(XX, YY, Z, levels=[-1, 0, 1],
               linestyles=['--', '-', '--'], colors=['gray', 'black', 'gray'])

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(f"{title}\nTrain Error: {train_err:.2f}  |  Test Error: {test_err:.2f}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend(loc='best', fontsize=8)
    plt.tight_layout()
    plt.show()

plot_svm(svm1, X1_train, y1_train, X_test, y_test,
         "Scenario 1: Linear SVM — Separable Data", e1_tr, e1_te)

plot_svm(svm2, X2_train, y2_train, X_test, y_test,
         "Scenario 2: Linear SVM (Soft Margin) — Non-Separable Data", e2_tr, e2_te)

# -----------------------------------------------
# QUESTION B: PAC Learning — Problem 2.24
# Target: f(x) = x^2, H = {h(x) = ax + b}
# x uniform on [-1, 1], dataset of 2 points
# -----------------------------------------------

print("\n" + "="*55)
print("  QUESTION B: PAC Learning — Problem 2.24")
print("="*55)

# --- Part (a): Analytic expression for g_bar(x) ---
print("\n--- Part (a): Average Function g_bar(x) ---")
print("Given 2 points (x1, x1^2) and (x2, x2^2), the line through them:")
print("  slope a = (x2^2 - x1^2)/(x2 - x1) = x1 + x2")
print("  intercept b = x1^2 - a*x1 = -x1*x2")
print("So g(x) = (x1+x2)*x - x1*x2")
print("Taking expectation over uniform x1, x2 on [-1,1]:")
print("  E[x1+x2] = 0, E[x1*x2] = 0")
print("=> g_bar(x) = 0  (the zero function)")

# --- Part (b): Experiment description ---
print("\n--- Part (b): Experiment Description ---")
print("1. Repeat N times:")
print("   - Sample x1, x2 independently and uniformly from [-1,1]")
print("   - Compute labels y1=x1^2, y2=x2^2")
print("   - Fit a line through (x1,y1) and (x2,y2) to get g(x) = ax + b")
print("2. Estimate g_bar(x) by averaging all g(x) across runs")
print("3. Estimate bias = E_x[(g_bar(x) - f(x))^2]")
print("4. Estimate var  = E_x[E_D[(g(x) - g_bar(x))^2]]")
print("5. Estimate E_out = E_x[E_D[(g(x) - f(x))^2]]")

# --- Part (c): Run the experiment ---
print("\n--- Part (c): Simulation Results ---")

N = 10000  # number of dataset samples
x_eval = np.linspace(-1, 1, 1000)  # points to evaluate on

rng = np.random.RandomState(0)
slopes = np.zeros(N)
intercepts = np.zeros(N)

for i in range(N):
    x1, x2 = rng.uniform(-1, 1, 2)
    # avoid duplicate points
    while x1 == x2:
        x2 = rng.uniform(-1, 1)
    a = x1 + x2
    b = -x1 * x2
    slopes[i] = a
    intercepts[i] = b

# g_bar(x) = mean_a * x + mean_b
mean_a = np.mean(slopes)
mean_b = np.mean(intercepts)
g_bar = mean_a * x_eval + mean_b

# f(x) = x^2
f = x_eval ** 2

# E_out = E_x[E_D[(g(x) - f(x))^2]]
# For each hypothesis g_i and each x in x_eval:
g_all = np.outer(slopes, x_eval) + intercepts[:, np.newaxis]  # shape (N, 1000)
f_eval = x_eval ** 2

E_out = np.mean(np.mean((g_all - f_eval) ** 2, axis=1))

# bias = E_x[(g_bar(x) - f(x))^2]
bias = np.mean((g_bar - f_eval) ** 2)

# var = E_x[E_D[(g(x) - g_bar(x))^2]]
var = np.mean(np.mean((g_all - g_bar) ** 2, axis=1))

print(f"  g_bar(x) ≈ {mean_a:.4f}*x + {mean_b:.4f}  (should be ≈ 0)")
print(f"  E_out (simulated) = {E_out:.4f}")
print(f"  Bias  (simulated) = {bias:.4f}")
print(f"  Var   (simulated) = {var:.4f}")
print(f"  Bias + Var        = {bias + var:.4f}")

# Plot g_bar(x) vs f(x)
plt.figure(figsize=(7, 5))
plt.plot(x_eval, f_eval, 'b-', linewidth=2, label='$f(x) = x^2$')
plt.plot(x_eval, g_bar, 'r--', linewidth=2, label=r'$\bar{g}(x) \approx 0$')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Problem 2.24: Average Hypothesis vs Target Function')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Part (d): Analytic values ---
print("\n--- Part (d): Analytical Computation ---")
print("bias  = E_x[(g_bar(x) - f(x))^2] = E_x[x^4] = 1/5  = 0.2000")
print("var   = E_x[Var_D[g(x)]]")
print("      = E_x[E_D[(a*x - b)^2]] - 0")
print("      = E_x[x^2 * Var(a) + Var(b)]")
print("      Var(a) = Var(x1+x2) = 2*(1/3) = 2/3")
print("      Var(b) = Var(x1*x2) = 1/9")
print("      => var = (2/3)*E[x^2] + 1/9 = (2/3)*(1/3) + 1/9 = 2/9 + 1/9 = 1/3 ≈ 0.3333")
print("E_out = bias + var = 1/5 + 1/3 = 8/15 ≈ 0.5333")