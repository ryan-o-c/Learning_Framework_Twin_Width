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

def get_graphs():
    # subdirectories = [name for name in os.listdir('classes')]
    subdirectories = [name for name in os.listdir('classes') if "rook" not in name]

    tww_dir_list = []
    for dir in subdirectories:
        tww_dir_list.append(sorted(os.listdir('classes/' + dir + '/data/train/tww')))

    dir = zip(subdirectories, tww_dir_list)

    graphs = []
    tww = []

    for type, directory in dir:
        for file in directory:
            with open(os.path.join('classes/' + type + '/data/train/tww', file), 'r') as f:
                graph_tww = f.readline().strip('\n')

                if graph_tww == 'The graph was not completely contracted.' or graph_tww == '' or graph_tww == '1' or graph_tww == '6' or graph_tww == '11':
                    continue
                
                j = 1
                while True:
                    tww.append(graph_tww)
                    
                    try:
                        with open(os.path.join('classes/' + type + '/data/train/graphs', file[:-3] + '_' + str(j) + '.gr'), 'r') as f:
                            G = nx.Graph()

                            first_line = f.readline().strip('\n').split(' ')
                            for i in range(int(first_line[2])):
                                G.add_node(i)
                            
                            for line in f:
                                line = line.strip('\n').split(' ')
                                if line[2] == 'r':
                                    G.add_edge(int(line[0]) - 1, int(line[1]) - 1, capacity=1, colour='r')
                                else:
                                    G.add_edge(int(line[0]) - 1, int(line[1]) - 1, capacity=1, colour='b')
                            
                            graphs.append(G)
                    except FileNotFoundError:
                    
                        break
                    j += 1  
    
    return graphs, tww

# def extract_feature(graph, tww):
#     # print("inside fork?",nx.__version__)
#     # print("Current virtual environment:", sys.prefix)
#     graph_features = []

#     avg_degree_centrality = sum(nx.degree_centrality(graph).values()) / graph.number_of_nodes()
#     avg_neighbor_degree = sum(nx.average_neighbor_degree(graph).values()) / graph.number_of_nodes()
#     avg_degree_connectivity = sum(nx.average_degree_connectivity(graph).values()) / graph.number_of_nodes()
#     density = nx.density(graph)
#     is_tree = nx.is_tree(graph)
#     is_bipartite = nx.is_bipartite(graph)
#     is_planar, _ = nx.check_planarity(graph)
#     average_clustering = nx.average_clustering(graph)
#     node_connectivity = nx.node_connectivity(graph)
#     diameter = nx.diameter(graph)
#     jc = list(nx.jaccard_coefficient(graph))
#     if len(jc) == 0:
#         avg_jaccard_coefficient = 0.5
#     else:
#         avg_jaccard_coefficient = sum(x[2] for x in jc) / len(jc)
#     avg_shortest_path_len = nx.average_shortest_path_length(graph)

#     co_occurrence = 0
#     count = 0
#     for index1, n1 in enumerate(graph.nodes):
#         for index2, n2 in enumerate(list(graph.nodes)[index1 + 1:], start=index1 + 1):
#             cut_size = nx.minimum_cut(graph, n1, n2)
#             size_union = len(set(graph.neighbors(n1)).union(set(graph.neighbors(n2))))
#             co_occurrence += (cut_size[0] / size_union)
#             count += 1
#     avg_co_occurrence = co_occurrence / count

#     """
#     if graph.number_of_nodes() == 2 and graph.number_of_edges() == 1:
#         assortativity = 0
#     else:
#         assortativity = nx.degree_assortativity_coefficient(graph)
#     """

#     num_red_edges = 0
#     for u, v, data in graph.edges(data=True):
#         if data['colour'] == 'r':
#             num_red_edges += 1

#     max_red_degree = 0
#     for node in graph.nodes:
#         red_degree = 0
#         for u, v, data in graph.edges(node, data=True):
#             if data['colour'] == 'r':
#                 red_degree += 1
#         if red_degree > max_red_degree:
#             max_red_degree = red_degree

#     graph_features.append([graph.number_of_nodes(), graph.number_of_edges(),
#                         density, average_clustering, is_tree, is_bipartite, is_planar,
#                         avg_degree_centrality, avg_degree_connectivity, avg_neighbor_degree, node_connectivity,
#                         diameter, avg_jaccard_coefficient, avg_shortest_path_len, avg_co_occurrence,
#                         num_red_edges, max_red_degree])

#     graphs_df = pd.DataFrame(graph_features, columns=['num_nodes', 'num_edges', 'density', 
#                                                         'avg_clustering', 'is_tree', 'is_bipartite', 'is_planar', 'avg_degree_centrality', 
#                                                         'avg_degree_connectivity', 'avg_neighbor_degree', 'node_connectivity',
#                                                         'diameter', 'avg_jaccard_coefficient', 'avg_shortest_path_len', 'avg_co_occurrence',
#                                                         'num_red_edges', 'max_red_degree'])

#     return graphs_df, tww

def extract_feature(graph, tww):
    # Convert the networkx graph to an igraph graph
    g = ig.Graph.from_networkx(graph)
    
    num_nodes = g.vcount()
    num_edges = g.ecount()

    # Randomly sample nodes
    sample_size = max(min(num_nodes, 40), (num_nodes // 10))
    
    # If the graph has fewer than 50 nodes, sample all nodes
    if num_nodes < 40:
        sampled_nodes = list(range(num_nodes))
        sample_size = num_nodes  # Set sample_size to num_nodes for small graphs
    else:
        sampled_nodes = random.sample(range(num_nodes), sample_size)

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
        cosine_pairs = g.similarity_dice(pairs=sampled_pairs)  # Dice similarity can approximate cosine
        avg_cosine_similarity = sum(cosine_pairs) / len(cosine_pairs) if cosine_pairs else 0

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
        num_red_edges, max_red_degree, proportion_nonzero_red_degree, average_red_degree_nonzero, avg_cosine_similarity
    ])

    graphs_df = pd.DataFrame(
        graph_features,
        columns=[
            'num_nodes', 'num_edges', 'density', 'avg_clustering', 'is_tree',
            'is_bipartite', 'avg_degree_centrality', 'avg_neighbor_degree',
            'node_connectivity', 'diameter', 'avg_jaccard_coefficient',
            'avg_shortest_path_len', 'avg_co_occurrence', 'num_red_edges',
            'max_red_degree', "proportion_nonzero_red_degree", "average_red_degree_nonzero", "avg_cosine_similarity"
        ]
    )

    return graphs_df, tww


def process_chunk(chunk_graphs, chunk_tww):
    # Assuming extract_feature is defined elsewhere
    results = [extract_feature(graph, tww) for graph, tww in zip(chunk_graphs, chunk_tww)]
    return results

def parallel_extract_feature(graphs, tww, num_processses):
    # Split the lists into chunks
    chunk_size = len(graphs) // num_processses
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
    X_df = pd.DataFrame(X, columns=['num_nodes', 'num_edges', 'density', 'avg_clustering', 'is_tree',
                                    'is_bipartite', 'avg_degree_centrality', 'avg_neighbor_degree',
                                    'node_connectivity', 'diameter', 'avg_jaccard_coefficient',
                                    'avg_shortest_path_len', 'avg_co_occurrence', 'num_red_edges',
                                    'max_red_degree', "proportion_nonzero_red_degree", "average_red_degree_nonzero", "avg_cosine_similarity"
                                ])                        
                        # ['num_nodes', 'num_edges', 'density', 
                        #             'avg_clustering', 'is_tree', 'is_bipartite', 'is_planar', 'avg_degree_centrality', 
                        #             'avg_degree_connectivity', 'avg_neighbor_degree', 'node_connectivity',
                        #             'diameter', 'avg_jaccard_coefficient', 'avg_shortest_path_len', 'avg_co_occurrence',
                        #             'num_red_edges', 'max_red_degree'])
    
    return X_df, y

def main():
    num_processes = os.cpu_count() - 1
    graphs, tww = get_graphs()
    X, y = parallel_extract_feature(graphs, tww, num_processes)  
    pd.to_pickle(X, 'ig_X.pkl')
    pd.to_pickle(y, 'ig_y.pkl')

if __name__ == '__main__':
    main() 