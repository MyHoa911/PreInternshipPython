import random
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Coordinate Dataset
# ============================================================

# Node 0 is the depot.
# Nodes 1-15 are customer locations.
coordinates = {
    0: (50, 50),   # Depot
    1: (20, 30),
    2: (25, 40),
    3: (35, 65),
    4: (40, 20),
    5: (45, 75),
    6: (55, 25),
    7: (60, 60),
    8: (65, 35),
    9: (70, 80),
    10: (75, 45),
    11: (80, 20),
    12: (30, 80),
    13: (15, 55),
    14: (85, 65),
    15: (90, 40)
}

customers = list(range(1, 16))
depot = 0


# ============================================================
# 2. Distance Calculation
# ============================================================

def euclidean_distance(node_a, node_b):
    """
    Calculate the Euclidean distance between two nodes.
    """
    x1, y1 = coordinates[node_a]
    x2, y2 = coordinates[node_b]
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def create_distance_matrix():
    """
    Create a distance matrix for all nodes.
    """
    nodes = list(coordinates.keys())
    distance_matrix = pd.DataFrame(index=nodes, columns=nodes)

    for i in nodes:
        for j in nodes:
            distance_matrix.loc[i, j] = round(euclidean_distance(i, j), 2)

    return distance_matrix


# ============================================================
# 3. Route Distance Functions
# ============================================================

def route_distance(route):
    """
    Calculate the total distance of one vehicle route.
    The route starts from the depot and returns to the depot.
    """
    full_route = [depot] + route + [depot]
    total = 0

    for i in range(len(full_route) - 1):
        total += euclidean_distance(full_route[i], full_route[i + 1])

    return total


def split_routes(chromosome):
    """
    Split one chromosome into two vehicle routes.

    Vehicle 1 serves the first 8 customers.
    Vehicle 2 serves the remaining 7 customers.
    """
    vehicle_1_route = chromosome[:8]
    vehicle_2_route = chromosome[8:]
    return vehicle_1_route, vehicle_2_route


def total_distance(chromosome):
    """
    Calculate the total distance of both delivery vehicles.
    """
    vehicle_1_route, vehicle_2_route = split_routes(chromosome)

    distance_vehicle_1 = route_distance(vehicle_1_route)
    distance_vehicle_2 = route_distance(vehicle_2_route)

    return distance_vehicle_1 + distance_vehicle_2


# ============================================================
# 4. Initial Route Before Optimization
# ============================================================

def calculate_initial_route():
    """
    Use a simple sequential route as the initial route.
    """
    initial_chromosome = customers.copy()

    initial_vehicle_1, initial_vehicle_2 = split_routes(initial_chromosome)

    initial_distance_v1 = route_distance(initial_vehicle_1)
    initial_distance_v2 = route_distance(initial_vehicle_2)
    initial_total_distance = total_distance(initial_chromosome)

    return {
        "chromosome": initial_chromosome,
        "vehicle_1": initial_vehicle_1,
        "vehicle_2": initial_vehicle_2,
        "distance_v1": initial_distance_v1,
        "distance_v2": initial_distance_v2,
        "total_distance": initial_total_distance
    }


# ============================================================
# 5. Genetic Algorithm Functions
# ============================================================

def create_initial_population(population_size):
    """
    Create the initial GA population with random customer sequences.
    """
    population = []

    for _ in range(population_size):
        chromosome = customers.copy()
        random.shuffle(chromosome)
        population.append(chromosome)

    return population


def fitness(chromosome):
    """
    Fitness function.
    A shorter total distance gives a higher fitness value.
    """
    return 1 / total_distance(chromosome)


def tournament_selection(population, tournament_size=3):
    """
    Select one parent using tournament selection.
    """
    selected = random.sample(population, tournament_size)

    best = selected[0]
    for chromosome in selected:
        if fitness(chromosome) > fitness(best):
            best = chromosome

    return best.copy()


def order_crossover(parent_1, parent_2):
    """
    Apply Order Crossover (OX) to create one child chromosome.
    """
    size = len(parent_1)

    start, end = sorted(random.sample(range(size), 2))

    child = [None] * size

    # Copy a segment from Parent 1
    child[start:end + 1] = parent_1[start:end + 1]

    # Fill remaining positions using Parent 2 order
    parent_2_values = [customer for customer in parent_2 if customer not in child]

    index = 0
    for i in range(size):
        if child[i] is None:
            child[i] = parent_2_values[index]
            index += 1

    return child


def swap_mutation(chromosome, mutation_rate=0.1):
    """
    Apply Swap Mutation by exchanging the positions of two customers.
    """
    if random.random() < mutation_rate:
        index_1, index_2 = random.sample(range(len(chromosome)), 2)
        chromosome[index_1], chromosome[index_2] = chromosome[index_2], chromosome[index_1]

    return chromosome


def run_genetic_algorithm(
    population_size=50,
    generations=100,
    crossover_rate=0.9,
    mutation_rate=0.10,
    tournament_size=3,
    elitism_count=2,
    random_seed=5
):
    """
    Run the Genetic Algorithm and return the best route solution.
    """
    random.seed(random_seed)

    population = create_initial_population(population_size)
    best_distance_history = []

    for generation in range(generations):
        population = sorted(population, key=total_distance)

        # Save the best distance in each generation
        best_distance_history.append(total_distance(population[0]))

        # Keep the best solutions
        new_population = population[:elitism_count]

        # Create new children
        while len(new_population) < population_size:
            parent_1 = tournament_selection(population, tournament_size)
            parent_2 = tournament_selection(population, tournament_size)

            if random.random() < crossover_rate:
                child = order_crossover(parent_1, parent_2)
            else:
                child = parent_1.copy()

            child = swap_mutation(child, mutation_rate)
            new_population.append(child)

        population = new_population

    population = sorted(population, key=total_distance)

    best_solution = population[0]
    best_distance = total_distance(best_solution)

    return best_solution, best_distance, best_distance_history


# ============================================================
# 6. Evaluation Metrics
# ============================================================

def calculate_comparison(initial_total_distance, optimized_total_distance):
    """
    Calculate distance, estimated delivery time, and estimated cost.
    """
    average_speed = 30
    cost_per_distance_unit = 1

    initial_time = initial_total_distance / average_speed
    optimized_time = optimized_total_distance / average_speed

    initial_cost = initial_total_distance * cost_per_distance_unit
    optimized_cost = optimized_total_distance * cost_per_distance_unit

    distance_improvement = ((initial_total_distance - optimized_total_distance) / initial_total_distance) * 100
    time_improvement = ((initial_time - optimized_time) / initial_time) * 100
    cost_improvement = ((initial_cost - optimized_cost) / initial_cost) * 100

    comparison_table = pd.DataFrame({
        "Metric": [
            "Total Travel Distance",
            "Estimated Delivery Time",
            "Estimated Transportation Cost"
        ],
        "Before Optimization": [
            round(initial_total_distance, 2),
            round(initial_time, 2),
            round(initial_cost, 2)
        ],
        "After Optimization": [
            round(optimized_total_distance, 2),
            round(optimized_time, 2),
            round(optimized_cost, 2)
        ],
        "Improvement (%)": [
            round(distance_improvement, 2),
            round(time_improvement, 2),
            round(cost_improvement, 2)
        ]
    })

    return comparison_table


# ============================================================
# 7. Visualization Functions
# ============================================================

def plot_routes(vehicle_1_route, vehicle_2_route, title, filename=None):
    """
    Plot the routes of both delivery vehicles.
    """
    plt.figure(figsize=(8, 6))

    # Plot all customer points
    for node, (x, y) in coordinates.items():
        if node == 0:
            plt.scatter(x, y, marker="s", s=120, label="Depot")
            plt.text(x + 1, y + 1, "Depot", fontsize=9)
        else:
            plt.scatter(x, y, s=60)
            plt.text(x + 1, y + 1, f"C{node}", fontsize=9)

    # Plot Vehicle 1 route
    route_1 = [depot] + vehicle_1_route + [depot]
    x1 = [coordinates[node][0] for node in route_1]
    y1 = [coordinates[node][1] for node in route_1]
    plt.plot(x1, y1, marker="o", label="Vehicle 1")

    # Plot Vehicle 2 route
    route_2 = [depot] + vehicle_2_route + [depot]
    x2 = [coordinates[node][0] for node in route_2]
    y2 = [coordinates[node][1] for node in route_2]
    plt.plot(x2, y2, marker="o", label="Vehicle 2")

    plt.title(title)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend()
    plt.grid(True)

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches="tight")

    plt.show()


def plot_distance_comparison(initial_total_distance, optimized_total_distance, filename=None):
    """
    Plot the total travel distance before and after optimization.
    """
    plt.figure(figsize=(6, 5))

    labels = ["Before Optimization", "After Optimization"]
    values = [initial_total_distance, optimized_total_distance]

    plt.bar(labels, values)
    plt.title("Total Travel Distance Comparison")
    plt.ylabel("Distance Unit")

    for i, value in enumerate(values):
        plt.text(i, value + 5, round(value, 2), ha="center")

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches="tight")

    plt.show()


def plot_ga_progress(best_distance_history, filename=None):
    """
    Plot the GA optimization progress over generations.
    """
    plt.figure(figsize=(8, 5))

    plt.plot(best_distance_history)
    plt.title("Genetic Algorithm Optimization Progress")
    plt.xlabel("Generation")
    plt.ylabel("Best Total Distance")
    plt.grid(True)

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches="tight")

    plt.show()


# ============================================================
# 8. Main Execution
# ============================================================

if __name__ == "__main__":

    # Create distance matrix
    distance_matrix = create_distance_matrix()
    print("\nDistance Matrix:")
    print(distance_matrix)

    # Calculate initial route
    initial_result = calculate_initial_route()

    print("\nInitial Route Before Optimization")
    print("Vehicle 1:", initial_result["vehicle_1"])
    print("Vehicle 2:", initial_result["vehicle_2"])
    print("Vehicle 1 Distance:", round(initial_result["distance_v1"], 2))
    print("Vehicle 2 Distance:", round(initial_result["distance_v2"], 2))
    print("Initial Total Distance:", round(initial_result["total_distance"], 2))

    # Run Genetic Algorithm
    best_solution, optimized_total_distance, best_distance_history = run_genetic_algorithm()

    optimized_vehicle_1, optimized_vehicle_2 = split_routes(best_solution)

    optimized_distance_v1 = route_distance(optimized_vehicle_1)
    optimized_distance_v2 = route_distance(optimized_vehicle_2)

    print("\nOptimized Route After GA")
    print("Vehicle 1:", optimized_vehicle_1)
    print("Vehicle 2:", optimized_vehicle_2)
    print("Vehicle 1 Distance:", round(optimized_distance_v1, 2))
    print("Vehicle 2 Distance:", round(optimized_distance_v2, 2))
    print("Optimized Total Distance:", round(optimized_total_distance, 2))

    # Comparison table
    comparison_table = calculate_comparison(
        initial_result["total_distance"],
        optimized_total_distance
    )

    print("\nComparison Table:")
    print(comparison_table)

    # Save comparison table as CSV
    comparison_table.to_csv("comparison_results.csv", index=False)

    # Plot figures
    plot_routes(
        initial_result["vehicle_1"],
        initial_result["vehicle_2"],
        "Initial Delivery Routes Before Optimization",
        filename="figure_4_1_initial_routes.png"
    )

    plot_routes(
        optimized_vehicle_1,
        optimized_vehicle_2,
        "Optimized Delivery Routes After GA",
        filename="figure_4_2_optimized_routes.png"
    )

    plot_distance_comparison(
        initial_result["total_distance"],
        optimized_total_distance,
        filename="figure_4_3_distance_comparison.png"
    )

    plot_ga_progress(
        best_distance_history,
        filename="figure_4_4_ga_progress.png"
    )
