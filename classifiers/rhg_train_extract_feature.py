import os
import pandas as pd
import numpy as np
import networkx as nx
from concurrent.futures import ProcessPoolExecutor
import sys
import igraph as ig
import random

# Print the path to the currently active virtual environment
print("Current virtual environment:", sys.prefix)
print(nx.__version__)

def get_graphs(base_dir):
    graphs_dir = os.path.join(base_dir, 'graphs')
    tww_dir = os.path.join(base_dir, 'tww')

    # Initialize lists for graphs and twin widths
    graphs = []
    og_sizes = [] #Track how far into the contraction sequence we are!
    tww = []
    
    for graph_file in os.listdir(graphs_dir):
        # only consider .gr files starting with "rhg"
        if not graph_file.startswith("rhg") or not graph_file.endswith(".gr"):
            continue

        # remove suffix ".gr", then strip off the last "_<subindex>"
        base = graph_file[:-3]                # e.g. "rhg25_1000_10"
        prefix = base.rsplit('_', 1)[0]       # e.g. "rhg25_1000"

        # now build the tww filename
        tww_file = prefix + ".gr"             # e.g. "rhg25_1000.gr"

        graph_path = os.path.join(graphs_dir, graph_file)
        tww_path   = os.path.join(tww_dir, tww_file)

        if not os.path.exists(tww_path):
            print(f"[WARN] Missing twin width file for {graph_file} → expected {tww_file}")
            continue

#         print(f"Matched {graph_file} ⇄ {tww_file}")

#     # Iterate through graph files in the graphs directory
#     for graph_file in os.listdir(graphs_dir):
#         if not graph_file.startswith("rhg") or not graph_file.endswith(".gr"):
#             continue

#         # Extract the index `i` from the graph file name
#         file_index = graph_file[len("rhg"):-len(".gr")]

#         # Construct the corresponding twin width file name
#         tww_file = f"rhg{file_index}.gr"

#         # Full paths to the graph and tww files
#         graph_path = os.path.join(graphs_dir, graph_file)
#         tww_path = os.path.join(tww_dir, tww_file)

#         # Check if the twin width file exists
#         if not os.path.exists(tww_path):
#             print(f"Missing twin width file for {graph_file}")
#             continue

        # Read the twin width value
        with open(tww_path, 'r') as f:
            graph_tww = f.readline().strip('\n')
            if graph_tww == 'The graph was not completely contracted.' or graph_tww == '':
                continue
            tww.append(graph_tww)

        # Read the graph
        with open(graph_path, 'r') as f:
            G = nx.Graph()

            # Read the first line for metadata
            first_line = f.readline().strip('\n').split(' ')
            if(int(first_line[2])<=2):
                continue
            for i in range(int(first_line[2])):
                G.add_node(i)
            original_size = int(float(first_line[4]))

            # Add edges based on their color
            for line in f:
                line = line.strip('\n').split(' ')
                if line[2] == 'r':
                    G.add_edge(int(line[0]) - 1, int(line[1]) - 1, capacity=1, colour='r')
                else:
                    G.add_edge(int(line[0]) - 1, int(line[1]) - 1, capacity=1, colour='b')
            
            if G.number_of_nodes()<=2:
                continue

            graphs.append(G)
            og_sizes.append(original_size)

    return graphs, og_sizes, tww

def extract_feature(graph, original_size, tww):
    # Convert the networkx graph to an igraph graph
    g = ig.Graph.from_networkx(graph)
    
    num_nodes = g.vcount()
    num_edges = g.ecount()

    # # Randomly sample nodes
    # sample_size = (num_nodes // 5)
    
    # # If the graph has fewer than 50 nodes, sample all nodes
    # if num_nodes < 40:
    #     sampled_nodes = list(range(num_nodes))
    #     sample_size = num_nodes  # Set sample_size to num_nodes for small graphs
    # else:
    #     sampled_nodes = random.sample(range(num_nodes), sample_size)

    #Full monty
    sample_size = num_nodes
    sampled_nodes = random.sample(range(num_nodes), sample_size)

    # print(sample_size, "is the sample size for a graph of size", num_nodes)
    # Calculate the total number of possible pairs in the sampled nodes
    total_pairs = len(sampled_nodes) * (len(sampled_nodes) - 1) // 2

    # Adjust sample_size for pairs if it's larger than total_pairs
    # pair_sample_size = min(sample_size, total_pairs)
    pair_sample_size = total_pairs

    # Randomly sample pairs of nodes for pair-based calculations
    sampled_pairs = random.sample([(i, j) for i in sampled_nodes for j in sampled_nodes if i < j], pair_sample_size)

    # Initialize feature storage
    graph_features = []

    # Density (graph-wide)
    density = g.density()

    # Is the graph a tree? (graph-wide)
    is_tree = g.is_tree()

    # Is the graph bipartite? (graph-wide)
    is_bipartite = g.is_bipartite()

    # Average clustering coefficient (sampled nodes)
    clustering_coeffs = g.transitivity_local_undirected(mode="zero")
    average_clustering = np.mean(clustering_coeffs)

    # Degree centrality (sampled nodes)
    degree_centrality = g.degree(sampled_nodes, mode="all")
    avg_degree_centrality = np.mean(degree_centrality)

    # Average neighbor degree (sampled nodes)
    neighbor_degrees = g.neighborhood_size(sampled_nodes, order=1)
    avg_neighbor_degree = np.mean(neighbor_degrees)

    # Node connectivity (graph-wide approximation using sampled nodes)
    # Full graph but considering the random sampled nodes
    node_connectivity = g.edge_connectivity()

    # Diameter (graph-wide)
    # diameter = g.diameter()

    # Average shortest path length (full graph, sampled node pairs)
    total_shortest_path_length = 0
    valid_path_count = 0
    for n1, n2 in sampled_pairs:
        try:
            path_length = g.distances([n1], [n2])[0][0]
            total_shortest_path_length += path_length
            valid_path_count += 1
        except Exception:
            # If no path exists, skip the pair
            continue
    avg_shortest_path_len = total_shortest_path_length / valid_path_count if valid_path_count > 0 else None

    # Jaccard Coefficient (sampled nodes)
    avg_jaccard_coefficient = 0.5  # Default in case there are no pairs
    if sampled_pairs:
        jaccard_pairs = g.similarity_jaccard(pairs=sampled_pairs)
        avg_jaccard_coefficient = np.mean(jaccard_pairs) if jaccard_pairs else 0.5

    # Co-occurrence feature (using sampled pairs)
    co_occurrence = 0
    for n1, n2 in sampled_pairs:
        try:
            cut_size = g.mincut(source=n1, target=n2).value
            size_union = len(set(g.neighbors(n1)).union(set(g.neighbors(n2))))
            if size_union > 0:
                co_occurrence += cut_size / size_union
        except Exception:
            # If mincut cannot be calculated, skip the pair
            continue
    avg_co_occurrence = co_occurrence / len(sampled_pairs) if sampled_pairs else 0

    # Number of red edges and max red degree (using graph-wide edge attributes)
    num_red_edges = sum(1 for e in g.es if e["colour"] == "r")
    max_red_degree = 0
    red_degrees = []
    for v in g.vs:
        red_degree = sum(1 for e in g.incident(v) if g.es[e]["colour"] == "r")
        red_degrees.append(red_degree)
        max_red_degree = max(max_red_degree, red_degree)

    # Proportion of nodes with nonzero red degree
    num_nodes_with_red_degree = sum(1 for d in red_degrees if d > 0)
    proportion_nonzero_red_degree = num_nodes_with_red_degree / len(g.vs) if g.vs else 0

    # Average red degree of nodes with nonzero red degree
    average_red_degree_nonzero = (
        sum(d for d in red_degrees if d > 0) / num_nodes_with_red_degree
        if num_nodes_with_red_degree > 0
        else 0
    )

    # --- Normalization in Terms of Graph Size ---
    max_possible_degree = num_nodes - 1 if num_nodes > 0 else 1 #To normalise degree-related features

    # Normalize raw features (if applicable)
    norm_avg_degree_centrality = avg_degree_centrality / max_possible_degree
    norm_avg_neighbor_degree = avg_neighbor_degree / max_possible_degree
    norm_node_connectivity = node_connectivity / max_possible_degree
    # norm_diameter = diameter / num_nodes  # worst-case diameter scales roughly with num_nodes
    norm_avg_shortest_path_len = avg_shortest_path_len / num_nodes #scales roughly with num_nodes?
    norm_num_red_edges = num_red_edges / num_edges if num_edges > 0 else 0
    norm_max_red_degree = max_red_degree / max_possible_degree
    norm_cs_depth = num_nodes / original_size
    norm_average_red_degree_nonzero = average_red_degree_nonzero / max_possible_degree

    # For features that are already between 0 and 1 (density, clustering, jaccard, co-occurrence, proportions)
    norm_density = density
    norm_avg_clustering = average_clustering
    norm_avg_jaccard_coefficient = avg_jaccard_coefficient
    norm_avg_co_occurrence = avg_co_occurrence
    norm_proportion_nonzero_red_degree = proportion_nonzero_red_degree

    # Assemble the normalized features in the same order as before
    normalized_features = [
        num_nodes,
        norm_density,
        norm_avg_clustering,
        is_tree,
        is_bipartite,
        norm_avg_degree_centrality,
        norm_avg_neighbor_degree,
        norm_node_connectivity,
        norm_avg_jaccard_coefficient,
        norm_avg_shortest_path_len,
        norm_avg_co_occurrence,
        norm_num_red_edges,
        norm_max_red_degree,
        norm_proportion_nonzero_red_degree,
        norm_average_red_degree_nonzero,
        norm_cs_depth
    ]

    graph_features.append(normalized_features)

    graphs_df = pd.DataFrame(
        graph_features,
        columns=[
            'num_nodes', 'density', 'avg_clustering', 'is_tree',
            'is_bipartite', 'avg_degree_centrality', 'avg_neighbor_degree',
            'node_connectivity', 'avg_jaccard_coefficient',
            'avg_shortest_path_len', 'avg_co_occurrence', 'num_red_edges',
            'max_red_degree', "proportion_nonzero_red_degree", "average_red_degree_nonzero",
            'norm_cs_depth'
        ]
    )

    # # Store results
    # graph_features.append([
    #     num_nodes, num_edges, density, average_clustering, is_tree, is_bipartite,
    #     avg_degree_centrality, avg_neighbor_degree, node_connectivity, diameter,
    #     avg_jaccard_coefficient, avg_shortest_path_len, avg_co_occurrence,
    #     num_red_edges, max_red_degree, proportion_nonzero_red_degree, average_red_degree_nonzero
    # ])

    # graphs_df = pd.DataFrame(
    #     graph_features,
    #     columns=[
    #         'num_nodes', 'num_edges', 'density', 'avg_clustering', 'is_tree',
    #         'is_bipartite', 'avg_degree_centrality', 'avg_neighbor_degree',
    #         'node_connectivity', 'diameter', 'avg_jaccard_coefficient',
    #         'avg_shortest_path_len', 'avg_co_occurrence', 'num_red_edges',
    #         'max_red_degree', "proportion_nonzero_red_degree", "average_red_degree_nonzero"
    #     ]
    # )

    return graphs_df, tww

def process_chunk(chunk_graphs, original_sizes_chunk, chunk_tww):
    # Assuming extract_feature is defined elsewhere
    results = [extract_feature(graph, original_size, tww) for graph, original_size, tww in zip(chunk_graphs, original_sizes_chunk, chunk_tww)]
    return results

def parallel_extract_feature(graphs, original_sizes, tww, num_processes):
    # Split the lists into chunks
    chunk_size = max(1, len(graphs) // num_processes)
    graphs_chunks = [graphs[i:i + chunk_size] for i in range(0, len(graphs), chunk_size)]
    original_sizes_chunks = [original_sizes[i:i + chunk_size] for i in range(0, len(original_sizes), chunk_size)]
    tww_chunks = [tww[i:i + chunk_size] for i in range(0, len(tww), chunk_size)]
    
    # Initialize the executor
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        # Submit tasks to the executor
        futures = [executor.submit(process_chunk, graphs_chunk, original_sizes_chunk, tww_chunk) for graphs_chunk, original_sizes_chunk, tww_chunk in zip(graphs_chunks, original_sizes_chunks, tww_chunks)]
        
        # Collect the results
        results = [future.result() for future in futures]
    
    # Flatten the list of lists and rejoin the results
    X, y = zip(*[item for sublist in results for item in sublist])
    X = np.concatenate(X)
    y = np.array(y)
    X_df = pd.DataFrame(X, columns=[
            'num_nodes', 'density', 'avg_clustering', 'is_tree',
            'is_bipartite', 'avg_degree_centrality', 'avg_neighbor_degree',
            'node_connectivity', 'avg_jaccard_coefficient',
            'avg_shortest_path_len', 'avg_co_occurrence', 'num_red_edges',
            'max_red_degree', "proportion_nonzero_red_degree", "average_red_degree_nonzero",
            "norm_cs_depth"
        ])
    
    return X_df, y

def main(output_dir="rhg_data"):
    num_processes = os.cpu_count() - 1

    # Get the full paths of directories in "classes/planar"
#     directories = [os.path.join("classes/rhg/data", name) for name in os.listdir("classes/rhg") if os.path.isdir(os.path.join("classes/rhg", name))]
#     print("Processing this many planar parameter settings:", len(directories))

    # Get only the directory names (used for naming files)
    directories = "classes/rhg/data/train"
    param_names = ["rhg"] #[name for name in os.listdir("classes/rhg") if os.path.isdir(os.path.join("classes/rhg", name))]

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Loop through the directories
    for i in range(1):
        params = param_names[i]
        print("Processing directory:", i + 1, "out of", len(directories), "with parameter settings:", params)
        
        # Get the full path directly from directories
        full_path = directories #[i]

        # Call get_graphs or any other function with the full path
        graphs, original_sizes, tww = get_graphs(full_path)
        # graphs, tww = get_graphs(full_path)

        # Skip empty directories (no graphs or tww data)
        if not graphs or not tww:
            print(f"Skipping empty directory: {full_path}")
            continue

        # Extract features
        X, y = parallel_extract_feature(graphs, original_sizes, tww, num_processes)

        # Save with properly formatted file names in the output directory
        pd.to_pickle(X, os.path.join(output_dir, f'X_{params}.pkl'))
        pd.to_pickle(y, os.path.join(output_dir, f'y_{params}.pkl'))


if __name__ == '__main__':
    main() 