import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import sqrt

locations = {
    "Depot": (50, 50),
    "C1": (20, 30),
    "C2": (25, 40),
    "C3": (35, 65),
    "C4": (40, 20),
    "C5": (45, 75),
    "C6": (55, 25),
    "C7": (60, 60),
    "C8": (65, 35),
    "C9": (70, 80),
    "C10": (75, 45),
    "C11": (80, 20),
    "C12": (30, 80),
    "C13": (15, 55),
    "C14": (85, 65),
    "C15": (90, 40)
}


# Euclidean Distance Function

def euclidean_distance(point1, point2):
    return round(
        sqrt(
            (point1[0] - point2[0])**2 +
            (point1[1] - point2[1])**2
        ),
        2
    )

# Create Distance Matrix

nodes = list(locations.keys())

distance_matrix = pd.DataFrame(
    np.zeros((len(nodes), len(nodes))),
    index=nodes,
    columns=nodes
)

for i in nodes:
    for j in nodes:
        distance_matrix.loc[i, j] = euclidean_distance(
            locations[i],
            locations[j]
        )


# Display Matrix
print(distance_matrix)

# Heatmap Visualization

plt.figure(figsize=(12, 10))

sns.heatmap(
    distance_matrix,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    linewidths=0.5
)

plt.title("Distance Matrix Heatmap")
plt.xlabel("Destination Nodes")
plt.ylabel("Origin Nodes")

plt.tight_layout()

# Save image
plt.savefig("distance_heatmap.png", dpi=300)

# Show heatmap
plt.show()