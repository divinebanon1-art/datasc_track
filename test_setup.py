import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Create some data
x = np.linspace(0, 2 * np.pi, 100)
y = np.sin(x)

# Put it in a DataFrame
df = pd.DataFrame({"x": x, "y": y})
print(df.describe())

# Plot it
plt.figure()
plt.plot(df["x"], df["y"])
plt.title("Sine wave")
plt.xlabel("x")
plt.ylabel("sin(x)")
plt.savefig("sine_wave.png")
print("Plot saved to sine_wave.png")
