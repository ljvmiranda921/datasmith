import matplotlib.pyplot as plt
from matplotlib.patches import Patch

fig, ax = plt.subplots()
# If we set edgecolor to gray, the boundary and dots are gray
ax.bar([1], [1], color="#e6e6e6", hatch=".", edgecolor="#cccccc", linewidth=0.5)

# If we want white boundaries, we can draw the bar twice
ax.bar([2], [1], color="#e6e6e6", hatch="..", edgecolor="#b3b3b3", linewidth=0) # no boundary, gray dots
ax.bar([2], [1], facecolor="none", edgecolor="white", linewidth=0.5) # white boundary

plt.savefig("test_hatch.pdf")
