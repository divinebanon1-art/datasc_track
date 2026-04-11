from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %%
feature_names = [
	"sepal length (cm)",
	"sepal width (cm)",
	"petal length (cm)",
	"petal width (cm)",
]
species_names = ["setosa", "versicolor", "virginica"]

X, y = load_iris(return_X_y=True)

df = pd.DataFrame(X, columns=feature_names)
df["species"] = [species_names[i] for i in y]

# %%
# Mean feature values per species
mean_table = df.groupby("species", as_index=False)[feature_names].mean()
print("\nMoyenne des features par espece:")
print(mean_table)

# Reshape for easier grouped-bar plotting
mean_long = mean_table.melt(
	id_vars="species",
	value_vars=feature_names,
	var_name="feature",
	value_name="mean_value",
)



# %%
# 2 scatter plots for dispersion, colored by species
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="sepal width (cm)",
    hue="species",
    ax=axes[0],
    s=70,
    alpha=0.8,
)
axes[0].set_title("Sepal length vs Sepal width")
axes[0].set_xlabel("Sepal length (cm)")
axes[0].set_ylabel("Sepal width (cm)")

sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species",
    ax=axes[1],
    s=70,
    alpha=0.8,
)
axes[1].set_title("Petal length vs Petal width")
axes[1].set_xlabel("Petal length (cm)")
axes[1].set_ylabel("Petal width (cm)")

plt.tight_layout()
plt.show()
