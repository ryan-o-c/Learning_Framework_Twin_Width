#!/usr/bin/env python3
import sys
import os

# Read the graph from a file


def read_graph(f):
    file = open(f)

    # find first non-comment line
    line = find_next_line(file)
    params = line.split()
    if params[0] == "p":
        n = int(params[2])
        m = int(params[3])
    else:
        print("Input contains a non-comment line before the p-line.")
        raise Exception("MalformedInput", line)

    # initialize all edges and fill them with empty sets
    black_edges = {}
    red_edges = {}
    for i in range(1, n+1):
        black_edges[i] = set()
        red_edges[i] = set()

    # read the initial black edges
    for line in file.readlines():
        if line[0] != "c":
            (v, w) = line.split()
            add_edge(black_edges, (int(v), int(w)))

    return (black_edges, red_edges)


# Find the next line that does not contain a comment
def find_next_line(f):
    line = f.readline()
    # we have reached the end of the file
    if not line:
        return line
    # comment lines start with c
    while (line[0] == "c"):
        line = f.readline()
    return line

# Read the contraction sequence from a file


def read_sequence(f):
    seq = []
    file = open(f)
    for line in file.readlines():
        if line[0] == "c":
            continue
        (v, w) = line.split()
        seq.append((int(v), int(w)))
    return seq

# Return the maximum red degree of the graph


def red_deg(g):
    (black_edges, red_edges) = g
    tmp = 0
    for v in red_edges.keys():
        tmp = max(tmp, len(red_edges[v]))
    return tmp

# Test whether both endpoints of e are still part of the graph


def check_in_graph(g, e):
    (v, w) = e
    if v == w:
        print("The vertex " + str(v) + " cannot be contracted with itself")
        raise Exception("VertexSelfContraction", str(v))
    (black_edges, red_edges) = g
    if v not in black_edges and v not in red_edges:
        print("The vertex " + str(v) + " is not part of the graph anymore")
        raise Exception("VertexNotFound", str(v))
    if w not in black_edges and w not in red_edges:
        print("The vertex " + str(w) + " is not part of the graph anymore")
        raise Exception("VertexNotFound", str(w))

# Contracts the vertices in e in g and update the edges


def contract(g, e):

    # We need to consider several different situations regarding vertices z
    # and their relation to v and w
    (v, w) = e
    (black_edges, red_edges) = g
    remove_edge(black_edges, e)
    remove_edge(red_edges,   e)

    to_be_removed_black = []
    for zw in black_edges[w]:
        # If z is connected to w, but not to v, add a red edge
        if zw not in black_edges[v]:
            add_edge(red_edges, (zw, v))
        # As w will be removed, delete the edge
        to_be_removed_black.append((w, zw))

    to_be_removed_red = []
    for zw in red_edges[w]:
        # All red edges of w are transfered to v
        add_edge(red_edges, (zw, v))
        # Red edges replace black edges
        remove_edge(black_edges, (zw, v))
        # As w will be removed, delete the edge
        to_be_removed_red.append((w, zw))

    for ze in to_be_removed_red:
        remove_edge(red_edges, ze)

    for zv in black_edges[v]:
        # If z is connected to v, but not to w, replace the black edge by an red edge
        if zv not in black_edges[w]:
            add_edge(red_edges, (zv, v))
            to_be_removed_black.append((zv, v))

    for ze in to_be_removed_black:
        remove_edge(black_edges, ze)

    # For simplicity, remove w
    black_edges.pop(w)
    red_edges.pop(w)

# Add an edge e to the graph g


def add_edge(g, e):
    (v, w) = e
    if v != w:
        g[v].add(w)
        g[w].add(v)

# Remove an edge e grom the graph g (if it exists)


def remove_edge(g, e):
    (v, w) = e
    g[v].discard(w)
    g[w].discard(v)

# Check whether a given contraction sequence seq is valid for g.
# The sequence is only invalid if a removed vertex gets contracted or the graph is not contracted completely.


def check_sequence(g, seq):
    i = 1
    j = 1
    output_graph(g, j)
    j += 1
    for e in seq[:-1]:
        if i > 30:
            break

        check_in_graph(g, e)
        contract(g, e)

        if i % 2 == 0:
            output_graph(g, j)
            j += 1
        i += 1

def output_graph(g, i):
    # Create a mapping from original node numbers to new node numbers starting from 1
    original_nodes = sorted(g[0].keys())
    new_nodes_mapping = {original: new for new, original in enumerate(original_nodes, start=1)}

    # Create a new set with relabeled nodes
    relabeled_g0 = {new_nodes_mapping[node]: {new_nodes_mapping[connected_node] for connected_node in connections} for node, connections in g[0].items()}
    relabeled_g1 = {new_nodes_mapping[node]: {new_nodes_mapping[connected_node] for connected_node in connections} for node, connections in g[1].items()}

    black_edges = set()

    for node, connections in relabeled_g0.items():
        for connection in connections:
            # Ensure the edge is unique by sorting the nodes and converting them to a tuple
            edge = tuple(sorted([node, connection]))
            black_edges.add(edge)

    red_edges = set()

    for node, connections in relabeled_g1.items():
        for connection in connections:
            # Ensure the edge is unique by sorting the nodes and converting them to a tuple
            edge = tuple(sorted([node, connection]))
            red_edges.add(edge)

    filepath = os.path.join('graphs', sys.argv[1].split('/')[-1].split('.')[0] + '_' + str(i) + '.gr')

    with open(filepath, 'w', newline='\n') as out:
        n = max(max(relabeled_g0.keys()), max(relabeled_g1.keys()))
        m = len(black_edges) + len(red_edges)

        out.write("p tww " + str(n) + " " + str(m) + '\n')
        for edge in black_edges:
            out.write(str(edge[0]) + " " + str(edge[1]) + " b" + '\n')
        for edge in red_edges:
            out.write(str(edge[0]) + " " + str(edge[1]) + " r" + '\n')
    '''
    filepath = os.path.join('contraction', sys.argv[2].split('/')[-1].split('.')[0] + '_' + str(i) + '.gr')
    
    with open(sys.argv[2], 'r', newline='\n') as f, open(filepath, 'w', newline='\n') as out:
        for _ in range(i + 1):
            next(f)
        for line in f:
            line = line.strip().split(' ')
            if line[0] == 'c':
                continue
            out.write(str(new_nodes_mapping[int(line[0])]) + " " + str(new_nodes_mapping[int(line[1])]) + "\n")
    '''

# Read g and seq and check seq
if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: verify.py instance contraction_sequence.")
        exit(1)
    g = read_graph(sys.argv[1])
    seq = read_sequence(sys.argv[2])
    check_sequence(g, seq)
    exit(0)