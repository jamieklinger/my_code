#The below import are all that should be used in this assignment. Additional libraries are not allowed.
import numpy as np 
import math 
import scipy.sparse.csgraph 
import matplotlib.pyplot as plt 
import random 
import argparse
import collections
import sys

'''
==============================
The code below here is for your occupancy grid solution
==============================
'''

def read_map_from_file(filename):
    '''
    This functions reads a csv file describing a map and returns the map data
    Inputs:
        - filename (string): name of the file to read
    Outputs:
        - map (tuple): A map is a tuple of the form (grid_size, start_pos, goal_pos, [obstacles])
            grid_size is an tuple (length, height) representing the size of the map
            start_pos is a tuple (x, y) representing the x,y coordinates of the start position
            goal_pos is a tuple (x, y) representing the x,y coordinate of the goal position
            obstacles is a list of tuples. Each tuple represents a single  circular obstacle and is of the form (x, y, radius).
                x is an integer representing the x coordinate of the obstacle
                y is an integer representing the y coordinate of the obstacle
                radius is an integer representing the radius of the obstacle
    '''
    data=[]
    data=open(filename, 'r')
    data=(data.read()).split('\n')
    map=[]
    obstacles=[]
    for index in range (0,len(data)):
        line=data[index].split(',')
        line=[int(item) for item in line]
        print(line)
        if (index<3):
            map.append(tuple((line)))
        else:
            obstacles.append(tuple(line))
    map.append(tuple(obstacles))
    map=tuple(map)
    return map

def make_occupancy_grid_from_map(map_data, cell_size=5):
    '''
    This function takes a map and a cell size (the physical size of one "cell" in the grid) and returns a 2D numpy array, 
    with each cell containing a '1' if it is occupied and '0' if it is empty
    Inputs: map (tuple) - see read_map_from_file for description.
    Outputs: occupancy_grid - 2D numpy array
    '''
    grid_size=map_data[0]
    obstacles=map_data[3]
    occupancy_grid=np.zeros((int(int(grid_size[0])//cell_size), int(int(grid_size[1])//cell_size)))
    for x in range(0,int(grid_size[0])//cell_size):
        for y in range(0,int(grid_size[1])//cell_size):
            centre_of_cell=(float((x*cell_size)+(cell_size/2)), float((y*cell_size)+(cell_size/2)))
            for obstacle in obstacles:
                in_obstacle=False
                postion=(centre_of_cell[0]-(cell_size/2), centre_of_cell[1]-(cell_size/2))
                #loops through all points in the cell to see if any of them contain an obstacle
                for row_cell in range(0,cell_size+1):
                    for column_cell in range(0,cell_size+1):
                        distance=math.sqrt((obstacle[0]-(postion[0]+row_cell))**2+(obstacle[1]-(postion[1]+column_cell))**2)
                        if distance<=(obstacle[2]):
                            in_obstacle=True 
                if in_obstacle:
                    occupancy_grid[int(y)][int(x)]=1
    return occupancy_grid



def make_distance_matrix_from_occupancy_grid(occupancy_grid):
    '''
    This function converts an occupancy grid into an adjacency matrix. We assume that cells are connected to their neighbours unless the neighbour is occupied. 
    We also assume that the cost of moving from a cell to a neighbour is always '1' and allow only horizontal and vertical connections (i.e. no diagonals allowed).
    Inputs: occupancy_grid - a 2D (NxN) numpy array. An element with value '1' is occupied, while those with value '0' are empty.
    Outputs: A 2D (MxM where M=NxN) array. Element (i,j) contains the cost of travelling from node i to node j in the occupancy grid. 
    '''
    adjacencey_matrix=np.zeros((len(occupancy_grid)**2, len(occupancy_grid)**2))
    for row_index in range(0,len(occupancy_grid)):
        for column_index in range(0,len(occupancy_grid)):
            connected_neighbours=[]
            if occupancy_grid[row_index][column_index]==0:
                #only checks neighbours are inside grid
                if row_index!=0:
                    if occupancy_grid[row_index-1][column_index]==0:
                        connected_neighbours.append((row_index-1)*len(occupancy_grid)+column_index)
                if row_index!=len(occupancy_grid)-1:
                    if occupancy_grid[row_index+1][column_index]==0:
                        connected_neighbours.append((row_index+1)*len(occupancy_grid)+column_index)
                if column_index!=len(occupancy_grid)-1:
                    if occupancy_grid[row_index][column_index+1]==0:
                        connected_neighbours.append((row_index)*len(occupancy_grid)+column_index+1)
                if column_index!=0:
                    if occupancy_grid[row_index][column_index-1]==0:
                        connected_neighbours.append((row_index)*len(occupancy_grid)+column_index-1)
                for neighbour in connected_neighbours:
                    adjacencey_matrix[((row_index)*len(occupancy_grid)+column_index)][neighbour]=1
    return adjacencey_matrix
            


def get_path_from_predecessors(predecessors, map_data, grid, cell_size=5):
    '''
    This function takes a predecessors matrix, map_data and cell_size as input and returns the path from start to goal position. 
    We take the mid-point of each cell as the (x, y) coordinate for the path.
    Inputs: predecessors - a 1D numpy array (size = M = NxN, where N is the length of an occupancy grid) produced by scipy's implementation of Dijkstra's algorithm.
            Each element i tells us the index of the node we should travel to if we are in node j. 
            map_data -  (tuple) see read_map_from_file for description.
            cell_size - (integer) the physical size corresponding to a single cell in the grid.
    Outputs: path - A list of tuples (x, y), where (x, y) are the coordinates of a position we can travel to in the map. 
    '''
    start_vertex=get_cell_number_of_point(map_data, cell_size, map_data[1], grid)
    end_vertex=get_cell_number_of_point(map_data, cell_size, map_data[2], grid)
    if end_vertex==None:
        return None
    else:
        vertex=end_vertex
        vertices_visited=[]
        vertices_visited.append(((int(map_data[2][0])), int(map_data[2][1])))
        while vertex!=start_vertex:
            row=vertex%(int(map_data[0][0])//cell_size)
            column=vertex//(int(map_data[0][0])//cell_size)
            vertices_visited.append((row*cell_size+(cell_size/2),column*cell_size+(cell_size/2)))
            vertex=int(predecessors[vertex])
            if vertex==-9999:
                return None
        vertices_visited.append(((int(map_data[1][0])), int(map_data[1][1])))
        vertices_visited.reverse()
        return vertices_visited
def get_cell_number_of_point(map_data, cell_size, point, occupancy_grid):
    '''
    This function finds the cell number of the cell a point is in, if it's on the border of cells it will find the first cell 
    in which the point is in. It works by looping through the grid and checking if point is within the borders of the cell, if 
    this cell doesn't contain on obstacle then this is the cell the point is in. Once a valid cell has been found this cell will
    be returned. If all the cells the point is in are in obstacles, no cell is returned.
    Inputs are the map data from the file, size of a cell, the point and the occupancy grid
    Outputs the cell number
    '''
    grid_size=map_data[0]
    cell=point
    cell_found=False
    for x in range(0,int(grid_size[0])//cell_size):
        for y in range(0,int(grid_size[1])//cell_size):
            centre_of_cell=(float(x*cell_size+cell_size/2), float(y*cell_size+cell_size/2))
            if not cell_found:
                if occupancy_grid[x][y]==1:
                    cell_found=False
                elif cell[0]>=(centre_of_cell[0]-cell_size/2) and cell[1]>=(centre_of_cell[1]-cell_size/2) and cell[0]<=(centre_of_cell[0]+cell_size/2) and cell[1]<=(centre_of_cell[1]+cell_size/2):
                    cell=(x)*(grid_size[0]//cell_size)+(y)
                    cell_found=True
    if not cell_found:
        return None
    return cell

def plot_map(ax, map_data):
    '''
    This function plots a map given a description of the map
    Inputs:
    ax (matplotlib axis) - the axis the map should be drawn on
    map_data - a tuple describing the map. See definition in read_map_from_file function for details.
    '''
    if map_data:
        start_pos = map_data[1]
        goal_pos = map_data[2]
        obstacles = map_data[3]
        ax.plot(start_pos[0], start_pos[1], 'b*')
        for obstacle in obstacles:
            #Obstacle[0] is x position, [1] is y position and [2] is radius
            c_patch = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], color='red')
            ax.add_artist(c_patch)
        ax.plot(goal_pos[0], goal_pos[1], 'r*')
    else:
        print("No map data provided- have you implemented read_map_from_file?")

def plot_path(ax, path):
    '''
    This function plots the path found by your occupancy grid solutionby looping through all the cells in the path
    Inputs: ax (matplotlib axis) - the axis object where the path will be drawn
            path (list of tuples) - a list of points (x, y) representing the spatial co-ordinates of a path.
    '''
    ax.plot([point[0] for point in path], [point[1] for point in path])
    
def test_make_occupancy_grid():
    
    map0 = ((10,10), (1, 1), (9, 9), [])
    assert np.array_equal(make_occupancy_grid_from_map(map0, cell_size=1), np.zeros((10, 10))), "Test 1 - checking map 0 with cell size 10"
    
    map1 = ((10,10), (1, 1), (9, 9), [(5, 5, 2)])
    assert np.array_equal(make_occupancy_grid_from_map(map1, cell_size=10), np.array([[1]])), "Test 1 - checking map 1 with cell size 10"
    assert np.array_equal(make_occupancy_grid_from_map(map1, cell_size=5), np.array([[1, 1], [1, 1]])), "Test 2 - checking map 1 with cell size 5"

    map1_cell_size_2_answer = np.array([[0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0]])
    assert np.array_equal(make_occupancy_grid_from_map(map1, cell_size=2), map1_cell_size_2_answer), "Test 3 - checking map 1 with cell size 2"

    map2 = ((100,100), (1, 1), (9, 9), [(10, 10, 5), (90, 90, 5)])
    map2_answer = np.array([[1, 0, 0, 0, 0], 
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1]])

    occupancy_grid1 = np.array([[0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]])

    adjacency_matrix1 = np.array([[0., 1., 0., 1., 0., 0., 0., 0., 0.],
        [1., 0., 1., 0., 1., 0., 0., 0., 0.],
        [0., 1., 0., 0., 0., 1., 0., 0., 0.],
        [1., 0., 0., 0., 1., 0., 1., 0., 0.],
        [0., 1., 0., 1., 0., 1., 0., 1., 0.],
        [0., 0., 1., 0., 1., 0., 0., 0., 1.],
        [0., 0., 0., 1., 0., 0., 0., 1., 0.],
        [0., 0., 0., 0., 1., 0., 1., 0., 1.],
        [0., 0., 0., 0., 0., 1., 0., 1., 0.]])

    assert np.array_equal(make_distance_matrix_from_occupancy_grid(occupancy_grid1), adjacency_matrix1)

    occupancy_grid2 = np.array([[1, 1, 1],
        [1, 1, 1],
        [1, 1, 1]])

    adjacency_matrix2 = np.zeros((occupancy_grid2.size, occupancy_grid2.size))

    assert np.array_equal(make_distance_matrix_from_occupancy_grid(occupancy_grid2), adjacency_matrix2)

    occupancy_grid3 = np.array([[0, 1, 0],
        [0, 1, 0],
        [0, 1, 0]])

    adjacency_matrix3 = np.array([[0., 0., 0., 1., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 1., 0., 0., 0.],
        [1., 0., 0., 0., 0., 0., 1., 0., 0.],
        [0., 0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 1., 0., 0., 0., 0., 0., 1.],
        [0., 0., 0., 1., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 1., 0., 0., 0.]])
    assert np.array_equal(make_distance_matrix_from_occupancy_grid(occupancy_grid3), adjacency_matrix3)

def test_get_path():
    test_get_path_if_path_does_not_exist()
    test_get_path_if_path_exists()
    test_get_path_if_end_vertex_is_in_obstacle()
    test_get_path_if_start_vertex_is_in_obstacle()

def test_get_path_if_path_exists():
    predecessor=[-9999,0,1,0,-9999,2,3,6,5]
    grid=np.array([[0,0,0],[0,1,0],[0,0,0]])
    map_data=((3,3),(0,0),(2.5,2.5))
    list_of_vertices=np.array([(0, 0), (1.5, 0.5), (2.5, 0.5), (2.5, 1.5), (2.5, 2.5), (2, 2)])
    assert np.array_equal(get_path_from_predecessors(predecessor, map_data, grid, cell_size=1), list_of_vertices), "Test failed- incorrect path outputted"

def test_get_path_if_path_does_not_exist():
    predecessor=[-9999,-9999,-9999,-9999,-9999,-9999,-9999,-9999,-9999]
    grid=([[1,1,1],[1,1,1],[1,1,1]])
    map_data=((3,3),(0,0),(2,2))
    list_of_vertices=None
    assert np.array_equal(get_path_from_predecessors(predecessor, map_data, grid,  cell_size=1), list_of_vertices), "Test failed- no path exists"

def test_get_path_if_end_vertex_is_in_obstacle():
    predecessor=[-9999,-9999,-9999,0,-9999,2,3,-9999, -9999]
    grid=([[0,1,0],[0,1,0],[0,1,1]])
    map_data=((3,3),(0,0),(2.5,2.5))
    list_of_vertices=None
    assert np.array_equal(get_path_from_predecessors(predecessor, map_data, grid,  cell_size=1), list_of_vertices), "Test failed- no path exists, end vertex in obstacle"

def test_get_path_if_start_vertex_is_in_obstacle():
    grid=np.array([[1,1,0],[1,1,0],[0,0,0]])
    map_data=((3,3),(0,0),(2.5,2.5))
    cell_size=1
    start_vertex=get_cell_number_of_point(map_data, cell_size, map_data[1], grid)
    assert start_vertex==None, "Test failed- no path exists, start vertex in obstacle"
    

def test_occupancy_grid():
    test_get_path()
    test_make_occupancy_grid()
    test_occupancy_grid_with_maps()
    print("All tests passed")

def test_occupancy_grid_with_maps():
    test_occupancy_grid_with_map1()
    test_occupancy_grid_with_map2()
    test_occupancy_grid_with_map3()

def test_occupancy_grid_with_map3():
    print('Test for map 3')
    path=occupancy_grid('map3.csv')
    assert path==None, "Test failed- There is no valid path for map 3"

def test_occupancy_grid_with_map1():
    print('Test for map 1')
    path=occupancy_grid('map1.csv')
    assert path!=None, "Test failed- There is a valid path for map 1"

def test_occupancy_grid_with_map2():
    print('Test for map 2')
    path=occupancy_grid('map2.csv')
    assert path!=None, "Test failed- There is a valid path for map 2"

def occupancy_grid(file, cell_size=5):

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    map_data = read_map_from_file(file)
    plot_map(ax, map_data)
    grid = make_occupancy_grid_from_map(map_data, cell_size)
    distance_matrix = make_distance_matrix_from_occupancy_grid(grid)
    start_vertex=get_cell_number_of_point(map_data, cell_size, map_data[1], grid)
    path=None
    #if no valid path exists, the map is plotted without a path
    if start_vertex==None:
        plot_map(ax, map_data)
    else:
        predecessors = scipy.sparse.csgraph.shortest_path(csgraph=distance_matrix, directed=False, indices=start_vertex, return_predecessors=True)[1]
        path = get_path_from_predecessors(predecessors, map_data, grid, cell_size)
        if path==None:
            plot_map(ax, map_data)
        else:
            plot_path(ax, path)
    plt.show()
    if path==None:
        print('No valid path')
    return path

'''
==============================
The code below here is for your RRT solution
==============================
'''
def get_closest_node(list_of_nodes, point, list_of_nodes_that_produce_a_new_invalid_node):
    '''
    This function finds the closest node in a list to a point, that isn't in a list of invalid nodes. It works by
    searching through each node in the list and finding the distance between the point and each node, it then compares this distance
    with the current node with closest distance and if it's less the closest node is now this current node. However, it will also check if this node
    is in a list containing nodes that have been tried before and produced a new node that is invalid, either in an obstacle or outside of the grid.
    The closest node must not be in this list or the another node is used.
    Inputs are the list of nodes in the trees and the random point and a list of nodes that would make the new node invalid
    Output is the node that is the closest to the point
    '''
    closest_node=list_of_nodes[0]
    for node in list_of_nodes:
        closest_node_distance=math.sqrt((point[0]-closest_node[0])**2 + (point[1]-closest_node[1])**2)
        distance=math.sqrt((point[0]-node[0])**2 + (point[1]-node[1])**2)
        if distance<closest_node_distance:
            valid_node=True
            for invalid_node in list_of_nodes_that_produce_a_new_invalid_node:
                if(invalid_node==node):
                    valid_node=False
            if valid_node:
                closest_node=node
    return closest_node
def is_node_in_obstacle(obstacles, node):
    '''
    This function checks if a node is in an obstacle. It works by looping through all the obstacles and 
    checking if the distance between the centre of each obstacle and the node, is less than the radius of 
    the obstacle, which means the node would be in the obstacle
    The inputs are the list of obstacles with their centres and radii, the node being checked
    Outputs a boolean value whether the node is in an obstacle or not
    '''
    in_obstacle=False
    for obstacle in obstacles: 
        distance=math.sqrt((node[0]-obstacle[0])**2+(node[1]-obstacle[1])**2)
        if distance<=obstacle[2]:
            in_obstacle=True
    return in_obstacle

def does_node_exist(list_of_nodes, new_node):
    '''
    This function checks if a node is already in the tree. It works by looping through a list 
    of nodes that make up the tree and checking if any of these nodes match this new node
    Inputs are the list of existing nodes and new node
    Output is a boolean variable depending on if the new node already exists
    '''
    node_exists=False
    for node in list_of_nodes:
        if new_node==node:
            node_exists=True
    return node_exists

def get_valid_connection(list_of_nodes, step_size, point, map_data):
    '''
    This functions finds a valid connection for between an existing node and a new node in the direction of a random point. 
    It works by finding the closest node to this point and then generating a new node using this point and the step_size.
    It then checks the new node is not in an obstacle and the connection between the nodes doesnt go through an obstacle
    and that the new node doesn't already exist in the tree and that the new node is not outside the boundaries of the grid, if any of 
    these are true, then this closest node is now invalid for this random point. It then loops until a closest node is found that produces 
    a valid new node or all nodes in the tree have been checked and all are invalid. If all nodes are invalid no connection is returned   
    Inputs are list of nodes in the tree, the length of the step between an existing node and the new node, the random point, 
    the data about the map from the file
    Output is an array with the closest node and new node, representing a connection between them.
    '''
    list_of_nodes_that_produce_a_new_invalid_node=[]
    closest_node=get_closest_node(list_of_nodes, point, list_of_nodes_that_produce_a_new_invalid_node)
    new_node=get_new_node(closest_node, point, step_size)
    while (is_node_in_obstacle(map_data[3], new_node) or is_connection_in_obstacle(map_data[3], closest_node, new_node) or does_node_exist(list_of_nodes, new_node) or new_node[0]<0 or new_node[1]<0 or new_node[0]>=map_data[0][0] or new_node[1]>=map_data[0][1]) and len(list_of_nodes)!=len(list_of_nodes_that_produce_a_new_invalid_node):
        list_of_nodes_that_produce_a_new_invalid_node.append(closest_node)
        closest_node=get_closest_node(list_of_nodes, point, list_of_nodes_that_produce_a_new_invalid_node)
        new_node=get_new_node(closest_node, point, step_size)
    if (len(list_of_nodes)==len(list_of_nodes_that_produce_a_new_invalid_node)):
        return None
    return ([closest_node, new_node])
def is_connection_in_obstacle(obstacles, closest_node, new_node):
    '''
    This function will check if a connection between two nodes passes through an obstacle. It works by searching through lots of 
    points on the line in increments of 0.01 and checking if any of these points are in an obstacle, by getting the distance
    between the centre of cell and the point on the line and checking if it's less then radius of the obstacle which would
    mean the connection goes through an obstacle
    Inputs are the obstacles data, the closest node and new node which are the start and end points of the line 
    Outputs a boolean variable whether the connection passes through an obstacle
    '''
    path_in_obstacle=False
    x_distance=new_node[0]-closest_node[0]
    y_distance=new_node[1]-closest_node[1]
    x_step=x_distance/100
    y_step=y_distance/100
    x_value=closest_node[0]
    y_value=closest_node[1]
    for i in range(0,100):
        pointin_obstacle=is_node_in_obstacle(obstacles, [x_value, y_value])
        if pointin_obstacle:
            path_in_obstacle=True
        x_value=x_value+x_step
        y_value=y_value+y_step
    return path_in_obstacle
def get_new_node(closest_node, point, step_size):
    '''
    This function calcualtes the coordiantes of the new node. It finds the ratio between the vertical and 
    horizontal distances of the closest node and random point. If the change in y or x is 0 then new node will
    change by the step size just in the x or y direction respectively. It will increase or decrease depending on the postion
    of the random point relative to the closest node. Otherwise, it will use X^2+Y^2=step size and ratio=(Y/X), 
    where X and Y will be the distances between the closest node and the new node, both X and Y can be calculated. 
    It then checks the direction of the new node, depending on the position of random point relative to the closest node
    and changing the sign of X and/or Y if necessary.
    Inputs are the clostest node, the random point and the length of the stop
    Output is the position of this new node
    '''
    if ((point[0]-closest_node[0])==0):
        if point[1]<closest_node[1]:
            new_node=(closest_node[0],(closest_node[1])-step_size)
        else:
            new_node=(closest_node[0],(closest_node[1])+step_size)
    elif(point[1]-closest_node[1]==1):
        if point[0]<closest_node[0]:
            new_node=((closest_node[0])-step_size, closest_node[1])
        else:
            new_node=((closest_node[0])+step_size, closest_node[1])
    else:
        ratio=abs(point[1]-closest_node[1])/(point[0]-closest_node[0])
        horizontalDistance=(math.sqrt((step_size**2)/(1+(ratio)**2)))
        if (point[0]-closest_node[0])<0:
            horizontalDistance=-horizontalDistance
        verticalDistance=abs(horizontalDistance)*ratio
        if (point[1]-closest_node[1])<0:
            verticalDistance=-verticalDistance
        new_node=(int(horizontalDistance+closest_node[0]),int(verticalDistance+closest_node[1]))
    return new_node
def get_rrt_path(tree_pairs, map_data, list_of_nodes):
    '''
    This function generates the robot path from the tree. It first finds the node in the tree closest to the end position,
    by looping through each node and finding the shortest distance between end position and a node in the tree. 
    Then it works backwards finding the parent of this closest node and then the parent of this node and so on, until 
    the parent node is the start node. Each connection used in the path is added to an array storing all the connections of the path
    Inputs are 2D array of parent-child pairs, the map data from the file and list of all the nodes in the tree
    Outputs are a 2D array of the parent-child pairs that are on the path from the start node to the end node
    '''
    start_node=map_data[1]
    end_node=map_data[2]
    end_node_on_tree=list_of_nodes[0]
    for node in list_of_nodes:
        distance=math.sqrt((node[0]-end_node[0])**2+(node[1]-end_node[1])**2)
        if distance<math.sqrt((end_node_on_tree[0]-end_node[0])**2+(end_node_on_tree[1]-end_node[1])**2):
            end_node_on_tree=node
    current_node=end_node_on_tree
    list_of_connections_for_path=[]
    while current_node!=start_node:
        for connection in tree_pairs:
            if connection[1]==current_node:
                current_node=connection[0]
                list_of_connections_for_path.append(connection)
    list_of_connections_for_path.reverse()
    return list_of_connections_for_path

def plot_rrt_path(map_data, path, ax):
    '''
    This function plots the path the robot will take onto the grid and plots the start and end positions and the obstacles.
    It works by looping through the connections in the path and plotting each one individually 
    Inputs are the robot path, the map data from the file, ax (matplotlib axis) - the axis object where the path will be drawn
    '''
    for connection in path:
        ax.plot([connection[0][0], connection[1][0]], [connection[0][1], connection[1][1]], color='green')
    start_pos = map_data[1]
    goal_pos = map_data[2]
    obstacles = map_data[3]

    ax.plot(goal_pos[0], goal_pos[1], 'r*')
    ax.plot(start_pos[0], start_pos[1], 'b*')

    for obstacle in obstacles:
        #Obstacle[0] is x position, [1] is y position and [2] is radius
        c_patch = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], color='red')
        ax.add_patch(c_patch)

def rrt(map_file, step_size=10, num_points=100 , cell_size=5):
    '''
    This function generates a path for robot using rrt and plots it. It will loop through, generating a random point
    and using this point to create a connection from point in a tree to a new node. If there is no valid connection 
    generated from this random point the program will loop again with a new random point. Once the required number 
    of points is met, it stops looping. A path is then created from the tree and plotted on the graph
    Inputs are filename of the file with the map data, the step size and number of points for the tree
    '''
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    tree_pairs=[]
    map_data=read_map_from_file(map_file)
    grid_size=map_data[0]
    start_vertex=map_data[1]
    list_of_nodes=[]
    list_of_nodes.append(start_vertex)
    for point_index in range (0,num_points):
        point=(random.randint(map_data[1][0],grid_size[0]-1),random.randint(map_data[1][1],grid_size[0]-1))
        conncetion=get_valid_connection(list_of_nodes, step_size, point, map_data)
        if conncetion!=None:
            tree_pairs.append(conncetion)
            list_of_nodes.append(conncetion[1])
        else:
            point_index=point_index-1
    paths=get_rrt_path(tree_pairs, map_data, list_of_nodes)
    plot_rrt_path(map_data, paths, ax)
    plt.show()
    if paths==[]:
        print('No valid path')
    return paths


def test_rrt():
    test_node_in_obstacle()
    test_find_closest_node()
    test_if_node_exists()
    test_if_connection_is_in_obstacle()
    test_get_valid_connection()
    test_get_rrt_path()
    test_rrt_for_maps()
    print("All tests passed")
    
def test_node_in_obstacle():
    test_node_in_obstacle_if_node_is_not_in_obstacle()
    test_node_in_obstacle_if_node_is_in_obstacle()

def test_node_in_obstacle_if_node_is_in_obstacle():
    node=(1,1)
    obstacles=[(3,3,1),(0,0,2)]
    assert is_node_in_obstacle(obstacles, node)==True, "Test failed, incorrect boolean value should be True"

def test_node_in_obstacle_if_node_is_not_in_obstacle():
    node=(5,5)
    obstacles=[(3,3,1),(0,0,2)]
    assert is_node_in_obstacle(obstacles, node)==False, "Test failed, incorrect boolean value should be False"

def test_find_closest_node():
    test_find_closest_node_if_a_closest_node_exists()
    test_find_closest_node_if_the_closest_node_is_invalid()

def test_find_closest_node_if_a_closest_node_exists():
    list_of_nodes=[(2,2),(5,6),(2,7),(6,10)]
    point=(5,5)
    list_of_nodes_that_produce_a_new_invalid_node=[]
    assert get_closest_node(list_of_nodes, point, list_of_nodes_that_produce_a_new_invalid_node)==(5,6), "Test failed, wrong node"

def test_find_closest_node_if_the_closest_node_is_invalid():
    list_of_nodes=[(2,2),(5,6),(2,7),(6,10)]
    point=(5,5)
    list_of_nodes_that_produce_a_new_invalid_node=[(5,6)]
    assert get_closest_node(list_of_nodes, point, list_of_nodes_that_produce_a_new_invalid_node)==(2,7), "Test failed, wrong node"

def test_if_node_exists():
    test_if_node_exists_if_node_is_in_list()
    test_if_node_exists_if_node_is_not_in_list()

def test_if_node_exists_if_node_is_in_list():
    list_of_nodes=[(2,2),(5,6),(2,7),(6,10)]
    node=(2,2)
    assert does_node_exist(list_of_nodes, node)==True, "Test failed, incorrect boolean value should be True"

def test_if_node_exists_if_node_is_not_in_list():
    list_of_nodes=[(2,2),(5,6),(2,7),(6,10)]
    node=(11,10)
    assert does_node_exist(list_of_nodes, node)==False, "Test failed, incorrect boolean value should be False"

def test_if_connection_is_in_obstacle():
    test_if_connection_is_in_obstacle_if_connection_is_in_obstacle()
    test_if_connection_is_in_obstacle_if_connection_is_not_in_obstacle()

def test_if_connection_is_in_obstacle_if_connection_is_in_obstacle():
    obstacles=[(3,3,1),(0,0,2)]
    closest_node=(0,0)
    new_node=(3,4)
    assert is_connection_in_obstacle(obstacles, closest_node, new_node)==True, "Test failed, incorrect boolean value should be True"

def test_if_connection_is_in_obstacle_if_connection_is_not_in_obstacle():
    obstacles=[(3,3,1),(0,0,2)]
    closest_node=(5,5)
    new_node=(8,9)
    assert is_connection_in_obstacle(obstacles, closest_node, new_node)==False, "Test failed, incorrect boolean value should be False"

def test_get_valid_connection():
    test_get_valid_connection_if_not_valid_connection()
    test_get_valid_connection_if_valid_connection()

def test_get_valid_connection_if_valid_connection():
    list_of_nodes=[(2,2),(5,6),(2,7),(6,10)]
    step_size=1
    point=(5,5)
    map_data=((10,10),(0,0),(9,9),((3,3,1),(8,2,2)))
    assert (get_valid_connection(list_of_nodes, step_size, point, map_data))==[(5, 6), (5, 5)], "Test failed, incorrect connection"

def test_get_valid_connection_if_not_valid_connection():
    list_of_nodes=[(2,2),(5,6),(2,7),(6,10)]
    step_size=1
    point=(5,5)
    map_data=((10,10),(2,2),(9,9),((3,3,1),(8,2,10)))
    assert (get_valid_connection(list_of_nodes, step_size, point, map_data))==None, "Test failed, should be no connection"

def test_get_rrt_path():
    test_get_rrt_path_if_path_exists()

def test_get_rrt_path_if_path_exists():
    list_of_nodes=[(2,2),(5,6),(2,7),(6,10)]
    map_data=((10,10),(2,2),(9,9),((3,3,1),(8,2,10)))
    tree_pairs=[[(2,2),(5,6)],[(5,6),(6,10)]]
    assert (get_rrt_path(tree_pairs, map_data, list_of_nodes))==[[(2, 2), (5, 6)], [(5, 6), (6, 10)]], "Test failed, incorrect path"

def test_rrt_for_maps():
    test_rrt_for_map_1()
    test_rrt_for_map_2()
    test_rrt_for_map_3()

def test_rrt_for_map_1():
    print('Test for map 1')
    path=rrt('map1.csv')
    assert path!=[], "Test failed, there is a valid path for map 1"

def test_rrt_for_map_2():
    print('Test for map 2')
    path=rrt('map2.csv')
    assert path!=[], "Test failed, there is a valid path for map 2"


def test_rrt_for_map_3():
    print('Test for map 3')
    path=rrt('map3.csv')
    assert path==[], "Test failed, there is no valid path for map 3"

    

'''
==============================
The code below here is used to read arguments from the terminal, allowing us to run different parts of your code.
You should not need to modify this
==============================
'''

def main():

    parser = argparse.ArgumentParser(description=" Path planning Assignment for CPA 2024/25")
    parser.add_argument('--rrt', action='store_true')
    parser.add_argument('-test_rrt', action='store_true')
    parser.add_argument('--occupancy', action='store_true')
    parser.add_argument('-test_occupancy', action='store_true')
    parser.add_argument('-file')
    parser.add_argument('-cell_size', type=int)

    args = parser.parse_args()

    if args.occupancy:
        if args.file is None:
            print("Error - Occupancy grid requires a map file to be provided as input with -file <filename>")
            exit()
        else:
            if args.cell_size:
                occupancy_grid(args.file, args.cell_size)
            else:
                occupancy_grid(args.file)

    if args.test_occupancy:
        print("Testing occupancy_grid")
        test_occupancy_grid()

    if args.test_rrt:
        print("Testing RRT")
        test_rrt()
    
    if args.rrt:
        if args.file is None:
            print("Error - RRT requires a map file to be provided as input with -file <filename>")
            exit()
        else:
            rrt(args.file)

if __name__ == "__main__":
    main()



