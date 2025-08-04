# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Get dataset
df_sal = pd.read_csv("Salary_Data.csv")
print(df_sal.head())

# Data distribution
plt.title('Salary Distribution Plot')
sns.histplot(df_sal['Salary'])
plt.show()

# Splitting variables
X = df_sal.iloc[:, :1].values  # independent (YearsExperience)
y = df_sal.iloc[:, 1:].values  # dependent (Salary)

# Splitting dataset into test/train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

w = 0.0
b = 0.0
learning_rate = 0.01
epochs = 1000
n = len(X_train)

loss_history = []

for i in range(epochs):
    y_pred = w * X_train + b
    error = y_pred - y_train

    dw = (2/n) * np.sum(error * X_train)
    db = (2/n) * np.sum(error)

    w -= learning_rate * dw
    b -= learning_rate * db

    loss = np.mean(error ** 2)
    loss_history.append(loss)

    if i % 100 == 0:
        print(f"Epoch {i}: Loss = {loss:.4f}, w = {w:.4f}, b = {b:.4f}")


y_pred_test = w * X_test + b
y_pred_train = w * X_train + b

plt.scatter(X_train, y_train, color='lightcoral')
plt.plot(X_train, y_pred_train, color='firebrick')
plt.title('Salary vs Experience (Training Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

plt.scatter(X_test, y_test, color='lightcoral')
plt.plot(X_test, y_pred_test, color='firebrick')
plt.title('Salary vs Experience (Test Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

print(f"Learned coefficient (w): {w:.4f}")
print(f"Learned intercept (b): {b:.4f}")

