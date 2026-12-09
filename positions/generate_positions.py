import numpy as np

# Define parameters for the 32x32 arithmetic progression (a=0, d=0.5)
steps = np.arange(3) * 0.5

# Generate the 1,024 coordinates using a meshgrid
with open("positions_3x3.csv", mode="w") as file:
    file.write("x,y,z\n")  # Write the header
    for x in steps:
        for y in steps:
            file.write(f"{x:.2f},{y:.2f},0.00\n")

print("Successfully generated 'positions_3x3.csv'")
