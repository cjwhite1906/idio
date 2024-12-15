## This file is part of the materials for the ksingiak project.
## (c) Cameron White, 2020-2024

## ============================================================

"""
Tools Library for Python Development

Includes:
    -   Text File Read/Write Logic
    -   Graphviz UML Diagram Post-Processing
    -   Memoization
    -   List Manipulation
    -   String Manipulation
    -   Tree Structure Visualization

""" 



from functools import lru_cache, wraps
from typing import Callable, TypeVar, Type, Dict, Any, cast
from anytree import Node, RenderTree

import re




# ===== Text File Read/Write Logic

def read_file(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    return lines

def insert_lines(lines, new_lines, position):
    """
    Inserts new_lines into lines at the specified position.
    
    :param lines: Original list of lines from the file.
    :param new_lines: List of new lines to insert.
    :param position: Position at which to insert the new lines.
    :return: Modified list of lines with new lines inserted.
    """
    return lines[:position] + new_lines + lines[position:]

def write_file(file_path, lines):
    with open(file_path, 'w') as file:
        file.writelines(lines)


# ===== Graphviz UML Diagram Post-Processing
def add_connections(lines, edges):

    new_lines = []
    for edge in edges:
        child, parent, attr = edge
        # print(child, parent, attr) # DEBUGGING
        
        focus_line_child = [l for l in lines if re.search(r'\"\d+\" \[label=\"\{?'+child, l)][0]
        focus_line_parent = [l for l in lines if re.search(r'\"\d+\" \[label=\"\{?'+parent, l)][0]
        
        # --- DEBUGGING
        # print(focus_line_child)
        # print(focus_line_parent)
        
        n_child = re.search(r'\d+', focus_line_child).group()
        n_parent = re.search(r'\d+', focus_line_parent).group()
        
        # --- DEBUGGING
        # print(n_child)
        # print(n_parent)
        
        new_lines.append(f'"{n_child}" -> "{n_parent}" [arrowhead="diamond", arrowtail="none", fontcolor="red", label="{attr}", style="solid"];\n')
        
    # Insert new lines at a specified position (e.g., at the beginning, middle, or end)
    position_to_insert = -1  # Change this position as needed
    modified_lines = insert_lines(lines, new_lines, position_to_insert)
    
    return modified_lines
    

# ===== Memoization

T = TypeVar('T')
S = TypeVar('S')

def frozen(cls: Type[T]) -> Type[T]:
    """A class decorator that disallows assignment to instance variables after
    construction.

    Parameters:
        cls: class to modify.

    Returns:
        The given class, modified so that assignment to instance variable is
        disallowed after construction.
    """
    original_init = cls.__init__
    original_setattr = cls.__setattr__
    original_delattr = cls.__delattr__
    mutable_ids: Set[int] = set()
    @wraps(cls.__setattr__)
    def setattr_wrapper(self, name, value):
        if id(self) in mutable_ids:
            original_setattr(self, name, value)
        else:
            raise Exception("Cannot assign to field '" + name +
                            "' of immutable class '" + cls.__name__ + "'")
    @wraps(cls.__delattr__)
    def delattr_wrapper(self, name, value):
        if id(self) in mutable_ids:
            original_delattr(self, name, value)
        else:
            raise Exception("Cannot delete field '" + name +
                            "' of immutable class '" + cls.__name__ + "'")
    @wraps(cls.__init__)
    def init_wrapper(self, *args, **kwargs):
        mutable_ids.add(id(self))
        original_init(self, *args, **kwargs)
        mutable_ids.remove(id(self))

    setattr(cls, '__setattr__', setattr_wrapper)
    setattr(cls, '__delattr__',  delattr_wrapper)
    setattr(cls, '__init__', init_wrapper)
    return cls


class frozendict(Dict[Any, Any]):
    """An immutable variant of the built-in `dict` class."""

    def __init__(self, *args, **kwargs):
        super().update(dict(*args, **kwargs))
        
    def update(self, *args, **kwargs):
        raise Exception('Cannot modify a frozendict')

    __delattr__ = __delitem__ = __setattr__ = __setitem__ = clear = pop = \
                  popitem = setdefault =  cast(Callable[..., Any], update)


def memoized_parameterless_method(method: Callable[[T], S]) -> Callable[[T], S]:
    """A method decorator for parameterless methods of immutable classes that
    memoizes the return value to avoid recalculation.
    
    **Note: Adapted from the materials accompanying the book:
    'Mathematical Logic through Python' by Gonczarowski and Nisan,
    Cambridge University Press. Book site: www.LogicThruPython.org
    (c) Yannai A. Gonczarowski and Noam Nisan, 2017-2022
    File name: logic_utils.py

    Parameters:
        method: method to modify.

    Returns:
        The given method, modified so that after its first execution, its
        functionality is replaced with simply returning the value calculated by
        its first execution. If the value calculated by the given method has a
        `copy`\ ``()`` method, then instead of returning this value, each
        execution of the returned method, including the first one, makes a fresh
        call to this `copy`\ ``()`` method and returns the result.
    """
    methodname = method.__name__
    @wraps(method)
    def wrapper(obj):
        value = method(obj)
        if hasattr(value, 'copy'):
            new_wrapper = lambda:value.copy()
        else:
            new_wrapper = lambda:value
        object.__setattr__(obj, methodname, wraps(method)(new_wrapper))
        return new_wrapper()
    return wrapper



# ===== List Manipulation

def get_list_depth(nested_list):
    """
    Calculate the depth of a nested list.

    :param nested_list: List containing individual elements and sub-lists.
    :return: The maximum depth of the nested list.
    
    Example:
            [1, [2, 3], [4, [5, 6]], 7, [8, 9]] -> 3
    """
    if not isinstance(nested_list, list):
        return 0
    elif not nested_list:
        return 1
    else:
        return 1 + max(get_list_depth(item) for item in nested_list)
        

def flatten_list(nested_list):
    """
    Flatten a list containing both individual elements and sub-lists into a single list.

    :param nested_list: List containing individual elements and sub-lists.
    :return: Flattened list with all individual elements.
    
    Example:
        nested_list = [1, [2, 3], [4, [5, 6]], 7, [8, 9]]
        flattened = flatten_list(nested_list) -> [1, 2, 3, 4, 5, 6, 7, 8, 9]
    
    """
    flat_list = []

    for item in nested_list:
        if isinstance(item, list):
            flat_list.extend(flatten_list(item))
        else:
            flat_list.append(item)

    return flat_list



def contains_subsequence(main_list, search_list):
    """
    Checks if any exact subsequences of search_list are contained as elements in main_list.

    :param main_list: List of lists in which to search for subsequences.
    :param search_list: Single list containing the sequence to search for.
    :return: List of found exact subsequences.
    
    Example:
        ( [A, B, C],  [[A, B], [C, D]] ) --> [[A, B]]
    """
    found_subsequences = []

    # Generate all possible subsequences of search_list
    def get_subsequences(seq):
        subsequences = []
        n = len(seq)
        for length in range(1, n + 1):
            for start in range(n - length + 1):
                subsequences.append(seq[start:start + length])
        return subsequences

    search_subsequences = get_subsequences(search_list)

    # Check if any subsequence is an element of main_list
    for subseq in search_subsequences:
        if subseq in main_list:
            found_subsequences.append(subseq)

    return found_subsequences
    
    
    
def replace_subsequences(search_list, subsequences, replacement):
        """
        Replace occurrences of subsequences in the search_list with the specified replacement value.

        :param search_list: The original list.
        :param subsequences: List of subsequences to replace.
        :param replacement: The value to replace subsequences with.
        :return: Modified list with subsequences replaced.
        """
        i = 0
        result = []
        while i < len(search_list):
            matched = False
            for subseq in subsequences:
                subseq_len = len(subseq)
                if search_list[i:i + subseq_len] == subseq:
                    result.append(replacement)
                    i += subseq_len
                    matched = True
                    break
            if not matched:
                result.append(search_list[i])
                i += 1
        return result
        
        
# ===== String Manipulation      
        
def apply_smallcaps(s : str) -> str:
    """Function to convert all capital letters in a string to small-caps casing specified by CSS parameters. Takes a string like '1sg.ERG' and returns a string like '1sg.<span style="font-variant: small-caps;">erg</span>'
    
    Parameters:
        s: String to be converted.

    Returns:
        A new string with smallcaps CSS formatted span element added.
    """
    out = []
    components = s.split('.')
    for c in components:
        if (c == c.upper()):
            out.append(f'<span style="font-variant: small-caps;">{c.lower()}</span>')
        else:
            out.append(c)
    return('.'.join(out))
 
 
 

# ===== Tree-Structure Visualization  
    
# Function to convert a nested tuple to a tree structure
def tuple_to_tree(t, parent=None):
    if isinstance(t, tuple):
        # Create a new node for each item in the tuple
        node = Node(t[0], parent=parent)
        for child in t[1:]:
            tuple_to_tree(child, parent=node)
    else:
        # If it's not a tuple, just create a leaf node
        Node(t, parent=parent)