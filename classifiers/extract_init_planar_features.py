# from sklearnex import patch_sklearn 
# patch_sklearn()
import json
import copy
import sys
import os
import re
import pandas as pd
import numpy as np
import networkx as nx
from concurrent.futures import ProcessPoolExecutor
import karateclub as kc
import igraph as ig
from joblib import load
from joblib import dump  # For saving the model
import random

# Print the path to the currently active virtual environment
print("Current virtual environment:", sys.prefix)

def get_graph_data(data_dir, tww_dir):
    """
    Reads graph files from a single directory, converts them to NetworkX graph objects,
    and extracts twin-width labels.

    Args:
        data_dir (str): The directory containing all graph and label files.

    Returns:
        tuple: (graphs, labels) - 
               graphs: List of NetworkX graph objects.
               labels: List of corresponding twin-width label integers.
    """
    graphs = []
    labels = []

    import os

    # 1) list *only* .gr files in the directory
    all_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".gr"))
    print(f"Found {len(all_files)} .gr files in {data_dir}")

    # 2) keep those whose header satisfies n == n1
    valid_graphs = []
    for fname in all_files:
        path = os.path.join(data_dir, fname)

        # read the very first line
        with open(path, "r") as f:
            header = f.readline().strip().split()

        # expected form:  p  tww  n  m  n1
        if len(header) < 5:
            continue
        try:
            n  = int(header[2])
            n1 = int(header[4])
        except ValueError:
            continue

        if n == n1:
            valid_graphs.append(fname)

    print(f"Graphs with n == n1: {len(valid_graphs)} of {len(all_files)}")


    # 3) Now only process these
    graph_files = valid_graphs  # already endswith .gr and startswith "planar"
    print("Processing", len(graph_files), "graphs")

    # for graph_file in graph_files:
    #     # strip ".gr", then split into [rhg25, 1000, 1]
    #     stem = graph_file[:-3]
    #     parts = stem.split("_")
    #     if len(parts) != 3:
    #         # unexpected format
    #         continue

    #     prefix, idx, tail = parts  # e.g. prefix="rhg25", idx="1000", tail="1"
    #     if tail != "1":
    #         # skip anything not the primary graph
    #         continue

    #     # Build paths
    #     graph_path = os.path.join(data_dir, graph_file)
    #     tww_fname  = f"{prefix}_{idx}.gr"          # e.g. rhg25_1000.gr
    #     tww_path   = os.path.join(tww_dir, tww_fname)

    #     # Ensure the corresponding twin-width file exists
    #     if not os.path.exists(tww_path):
    #         continue

    for graph_file in graph_files:
        # e.g. graph_file = "test_planar_graph_7.gr"
        m = re.search(r'_(\d+)\.gr$', graph_file)
        if not m:
            # doesn’t match our expectation
            continue
        idx = m.group(1)  # "7"

        # Build paths
        graph_path = os.path.join(data_dir, graph_file)

        # Use the same idx in the tww filename
        tww_fname = f"planar_tww_{idx}.gr"
        tww_path  = os.path.join(tww_dir, tww_fname)

        if not os.path.exists(tww_path):
            print(f"⚠️  Missing twin‐width for {graph_file} → looked for {tww_fname}")
            continue        


        try:
            with open(graph_path, 'r') as f:
                G = nx.Graph()

                # Read the first line for metadata
                first_line = f.readline().strip().split(' ')
                if first_line[0] != "p" or first_line[1] != "tww":
                    print("header issue")
                    continue  # Skip if header is malformed

                num_nodes = int(first_line[2])  # Extract number of nodes

                if num_nodes <= 2:
                    continue

                # Add nodes
                for i in range(num_nodes):
                    G.add_node(i)

                # # Process edges
                # for line in f:
                #     parts = line.strip().split(' ')
                #     if len(parts) < 3:
                #         raise ValueError("Malformed edge line")  # Trigger skipping of this graph

                #     node1, node2, color = int(parts[0]) - 1, int(parts[1]) - 1, parts[2]
                #     G.add_edge(node1, node2, capacity=1, colour=color)
                
                
                #Change the edge processing for testing -not super important as full dataset is filtered previously for u v colour
                for line in f:
                    parts = line.strip().split(' ')

                    # We expect at least 2 parts (node1, node2), color is optional
                    if len(parts) < 2:
                        continue  # Skip if there are fewer than 2 parts (invalid edge)

                    node1, node2 = int(parts[0]) - 1, int(parts[1]) - 1
                    color = 'b'  # Default color is black

                    if len(parts) >= 3:
                        if parts[2] == 'r':
                            continue  # Skip if color is red
                        elif parts[2] == 'b':
                            color = 'b'  # Explicitly set black if it is 'b'

                    # Add edge with the determined color
                    G.add_edge(node1, node2, capacity=1, colour=color)

                # Final check on number of nodes
                if G.number_of_nodes() <= 2:
                    continue

            # Read the corresponding twin-width label
            with open(tww_path, 'r') as f:
                try:
                    label = int(f.readline().strip())
                except ValueError:
                    print("twin width label wrong?")
                    continue  # Skip if the label is not a valid integer

            # Store the graph and label
            graphs.append(G)
            labels.append(label)

        except (ValueError, IndexError):
            continue  # If there's an issue, skip the entire graph

    return graphs, labels


def extract_feature(graph, tww):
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
    pair_sample_size = min(sample_size, total_pairs)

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
    average_clustering = sum(clustering_coeffs) / len(clustering_coeffs)

    # Degree centrality (sampled nodes)
    degree_centrality = g.degree(sampled_nodes, mode="all")
    avg_degree_centrality = sum(degree_centrality) / sample_size

    # Average neighbor degree (sampled nodes)
    neighbor_degrees = g.neighborhood_size(sampled_nodes, order=1)
    avg_neighbor_degree = sum(neighbor_degrees) / sample_size

    # Node connectivity (graph-wide approximation using sampled nodes)
    # Full graph but considering the random sampled nodes
    node_connectivity = g.edge_connectivity()

    # Diameter (graph-wide)
    diameter = g.diameter()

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
        avg_jaccard_coefficient = sum(jaccard_pairs) / len(jaccard_pairs) if jaccard_pairs else 0.5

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

    # Store results
    graph_features.append([
        num_nodes, num_edges, density, average_clustering, is_tree, is_bipartite,
        avg_degree_centrality, avg_neighbor_degree, node_connectivity, diameter,
        avg_jaccard_coefficient, avg_shortest_path_len, avg_co_occurrence,
        num_red_edges, max_red_degree, proportion_nonzero_red_degree, average_red_degree_nonzero
    ])

    graphs_df = pd.DataFrame(
        graph_features,
        columns=[
            'num_nodes', 'num_edges', 'density', 'avg_clustering', 'is_tree',
            'is_bipartite', 'avg_degree_centrality', 'avg_neighbor_degree',
            'node_connectivity', 'diameter', 'avg_jaccard_coefficient',
            'avg_shortest_path_len', 'avg_co_occurrence', 'num_red_edges',
            'max_red_degree', "proportion_nonzero_red_degree", "average_red_degree_nonzero"
        ]
    )

    return graphs_df, tww

def process_chunk(chunk_graphs, chunk_tww):
    # Assuming extract_feature is defined elsewhere
    results = [extract_feature(graph, tww) for graph, tww in zip(chunk_graphs, chunk_tww)]
    return results

def parallel_extract_feature(graphs, tww, num_processses):
    # Split the lists into chunks
    chunk_size = max(1, len(graphs) // num_processses)
    graphs_chunks = [graphs[i:i + chunk_size] for i in range(0, len(graphs), chunk_size)]
    tww_chunks = [tww[i:i + chunk_size] for i in range(0, len(tww), chunk_size)]
    
    # Initialize the executor
    with ProcessPoolExecutor(max_workers=num_processses) as executor:
        # Submit tasks to the executor
        futures = [executor.submit(process_chunk, graphs_chunk, tww_chunk) for graphs_chunk, tww_chunk in zip(graphs_chunks, tww_chunks)]
        
        # Collect the results
        results = [future.result() for future in futures]
    
    # Flatten the list of lists and rejoin the results
    X, y = zip(*[item for sublist in results for item in sublist])
    X = np.concatenate(X)
    y = np.array(y)
    X_df = pd.DataFrame(X, columns=[
            'num_nodes', 'num_edges', 'density', 'avg_clustering', 'is_tree',
            'is_bipartite', 'avg_degree_centrality', 'avg_neighbor_degree',
            'node_connectivity', 'diameter', 'avg_jaccard_coefficient',
            'avg_shortest_path_len', 'avg_co_occurrence', 'num_red_edges',
            'max_red_degree', "proportion_nonzero_red_degree", "average_red_degree_nonzero"
        ])
    
    return X_df, y

def main(data_dir="classes/planar/data/train/graphs", tww_dir="classes/planar/data/train/tww", output_dir="init_planar_data", model_dir="init_planar_embeddings"):
    num_processes = os.cpu_count() - 1  # Use all but one CPU

    # Ensure output and model directories exist
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print("Current working directory:", os.getcwd())
    print("Data directory:", os.path.abspath(data_dir))

    print("Loading graphs and labels...")
    graphs, labels = get_graph_data(data_dir, tww_dir)

    if not graphs or not labels:
        print("No valid graphs found. Exiting.")
        return

def main(root_dir="classes/planar",
         output_dir="init_planar_data",
         model_dir="init_planar_embeddings"):
    """
    Walk all subfolders of classes/planar/, gather graph+TWW data from each
    <root>/…/train/{graphs,tww}, then continue as before.
    """
    num_processes = os.cpu_count() - 1               # use all but one CPU
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    graphs, labels = [], []

    # ── iterate over every immediate child of classes/planar ──────────────
    for sub in sorted(os.listdir(root_dir)):
        sub_path = os.path.join(root_dir, sub)
        if not os.path.isdir(sub_path):
            continue                                 # skip stray files

        data_dir = os.path.join(sub_path, "graphs")
        tww_dir  = os.path.join(sub_path, "tww")

        if not (os.path.isdir(data_dir) and os.path.isdir(tww_dir)):
            print(f"Skipping {sub}: no train/graphs or train/tww")
            continue

        print(f"Loading graphs from {sub} …")
        some_graphs, some_labels = get_graph_data(data_dir, tww_dir)

        print(f"  ↳ added {len(some_graphs)} graphs")
        graphs.extend(some_graphs)
        labels.extend(some_labels)

    total = len(labels)
    print(f"\nFinished gathering data — total graphs: {total}")
    if total == 0:
        print("No valid graphs found. Exiting.")
        return

    # Step 1: Train GL2Vec on graphs
    print("Fitting GL2Vec model...")
    gl2vec_model = kc.GL2Vec(dimensions=32)
    gl2vec_model.workers = num_processes
    gl2vec_model.fit(graphs)

    # Step 2: Extract GL2Vec embeddings
    print("Generating GL2Vec embeddings...")
    gl2vec_features = gl2vec_model.get_embedding()

    # Step 3: Extract standard graph features
    print("Extracting standard graph features...")
    X_features, y = parallel_extract_feature(graphs, labels, num_processes)

    # **Validation: Ensure both feature matrices have the same number of rows**
    if X_features.shape[0] != gl2vec_features.shape[0]:
        raise ValueError(f"Feature count mismatch! Extracted features: {X_features.shape[0]}, GL2Vec: {gl2vec_features.shape[0]}")

    # Step 4: Merge GL2Vec embeddings with extracted features
    print("Merging GL2Vec and extracted features...")
    
    # Get column names from X_features
    feature_columns = list(X_features.columns)
    
    # Generate GL2Vec feature names dynamically
    gl2vec_feature_names = [f'gl2vec_{i}' for i in range(gl2vec_features.shape[1])]

    # Create DataFrame with combined features
    X_combined = pd.DataFrame(
        np.hstack((X_features.values, gl2vec_features)),
        columns=feature_columns + gl2vec_feature_names
    )

    # Step 5: Save the final dataset
    print("Saving dataset...")
    pd.to_pickle(X_combined, os.path.join(output_dir, 'init_planar_X.pkl'))
    pd.to_pickle(y, os.path.join(output_dir, 'init_planar_y.pkl'))

    # Step 6: Save the trained GL2Vec model
    print("Saving GL2Vec model for future inference...")
    dump(gl2vec_model, os.path.join(model_dir, 'init_planar_gl2vec.joblib'))

    print(f"Dataset saved in {output_dir}/init_planar_X.pkl and {output_dir}/init_planar_y.pkl")
    print(f"GL2Vec model saved in {model_dir}/init_planar_gl2vec.joblib")


if __name__ == '__main__':
    main()
