from collections import OrderedDict
from itertools import permutations, product, islice
from random import randint

from numpy.random import uniform


def batched(iterable, n):
    "Batch data into tuples of length n. The last batch may be shorter."
    # batched('ABCDEFG', 3) --> ABC DEF G
    if n < 1:
        raise ValueError('n must be at least one')
    it = iter(iterable)
    while batch := tuple(islice(it, n)):
        yield batch


def iter_mirror_configs(axis=(0, 1, 2)):
    for swapped_axes in permutations(axis):
        for new_directions in product([-1, 1], repeat=len(axis)):
            name = "_".join([["m", "p"][d > 0] + str(abs(a)) for a, d in zip(swapped_axes, new_directions)])
            yield name, swapped_axes, new_directions


def grid_search_iterator(param_dict):
    """
    Given a parameter dict
    Args:
        param_dict: iterables v with their keyword k
    Returns:
        yield a dict of parameters
    """
    for param_tuple in product(*param_dict.values()):
        yield {k: v for k, v in zip(param_dict.keys(), param_tuple)}


def rdm_uniform_space_iterator(interval_dict, n_samples, as_integer=False):
    """
    Returns an iterator given a dict
    Args:
        interval_dict:
        n_samples:
        as_integer:
    Returns:
        a param_dict for each demanded sample
    """
    for _ in range(n_samples):
        param_dict = {}
        for k, v in interval_dict.items():
            rdm_val = uniform(low=v[0], high=v[1], size=1)
            if as_integer:
                param_dict[k] = int(rdm_val[0])
            else:
                param_dict[k] = float(rdm_val[0])
        yield param_dict


def relative_grid_iterator(space_dict):
    """
    Given a dictionary defining a parameter space, iterate over all parameters of this space dict
    The iterator asserts that there is no looped dependency between parameters
    Args:
        space_dict: dict K:V where k is the name of the iterated parameters
                    and v is a list [start, stop, step] defining the sampling space for the param k
                    start, stop, step can be int, float, or string references to other parameters
    Returns:
        yields a dictionary K:V containing parameter names and their corresponding values
    """
    # TODO: clarify and simplify
    # A. check integrity of the dict given
    keys = space_dict.keys()
    for key, values in space_dict.items():
        start, stop, step = values
        if isinstance(start, str):
            assert start in keys, f"Expected {key} start:{start} to be in param_names {keys}"
            assert start != key, f"Expected start:{start} to not be self referencing, here it references param {key}"
        if isinstance(stop, str):
            assert stop in keys, f"Expected {key} stop:{stop} to be in param_names {keys}"
            assert stop != key, f"Expected stop:{stop} to not be self referencing, here it references param {key}"
        assert isinstance(step, (int, float)), f"Step value should be a number, here {step}, {type(step)}"
        assert step > 0, f"Step should be positive, here {step}"

    # B. organize iteration order based on dependency
    dependency = {k: [v for v in space_dict[k] if isinstance(v, str)] for k in space_dict.keys()}
    assert [] in dependency.values(), "At least one parameter space must not contain any reference to other params"
    # check that dependency has no cycle using BFS
    # 1. Compute incoming edges for all nodes in graph and initialize visited as 0
    visited = 0
    in_degree = {k: 0 for k in keys}
    for k, vs in dependency.items():
        for v in vs:
            in_degree[v] += 1
    # 2. Pick all vertices with 0 incoming edge and add them to a queue
    queue = [k for k in keys if in_degree[k] == 0]
    param_order = []  # leaf to root (independent to dependent)
    while queue:
        # 3. remove a vertex from the queue
        current_node = queue.pop(0)
        param_order.insert(0, current_node)
        visited += 1
        for n in dependency[current_node]:
            in_degree[n] -= 1
            if in_degree[n] == 0:
                queue.append(n)
    assert visited == len(keys), "There is a cycle in the parameter dependency"

    # C. Initialize parameters
    current_state = {k: None for k in keys}
    for param in param_order:
        # 1. get tuple values
        start_val, stop_val, _ = space_dict[param]
        stop_val = current_state[stop_val] if isinstance(stop_val, str) else stop_val
        start_val = current_state[start_val] if isinstance(start_val, str) else start_val
        # 2. initialize
        current_state[param] = start_val
        # 3. check validity
        assert current_state[param] is not None, f"Initialization Error {current_state}"
        assert start_val < stop_val, f"Wrong param initialization for param {param}, " \
                                     f"expected start < stop, here: {start_val}, {stop_val}"
    yield current_state.copy()

    # D. Yield parameters
    cursor = len(keys) - 1
    can_continue = True
    to_init = [False] * len(keys)
    while can_continue:
        # get useful values
        key = param_order[cursor]
        start_val, stop_val, step_val = space_dict[key]
        start_val = current_state[start_val] if isinstance(start_val, str) else start_val
        stop_val = current_state[stop_val] if isinstance(stop_val, str) else stop_val
        assert (start_val < stop_val), f"Impossible range given: [{start_val},{stop_val}]"
        can_increment = (current_state[key] + step_val) < stop_val
        # if init possible, do it
        if to_init[cursor]:
            current_state[key] = start_val
            to_init[cursor] = False
            if cursor + 1 < len(keys):
                cursor += 1
            else:
                yield current_state.copy()
        elif can_increment:
            current_state[key] += step_val
            # move right (if possible to move right): reset state, then move to right
            if cursor + 1 < len(keys):
                cursor += 1
            else:
                yield current_state.copy()
        else:  # can't increment so move left
            if cursor - 1 >= 0:
                to_init[cursor] = True
                cursor -= 1
            else:  # if it can't move left then exit the loop
                can_continue = False


def get_iterator_from_args(arguments, iteration_mode="grid"):
    # 1. return the right iterator for the prompted type
    if iteration_mode == "grid":
        clean_dict = clean_args_for_grid_iterator(arguments)
        iterator = relative_grid_iterator(clean_dict)
    elif iteration_mode == "random":
        n_samples, clean_dict = clean_args_for_random_iterator(arguments)
        iterator = rdm_uniform_space_iterator(clean_dict, n_samples=n_samples)
    elif iteration_mode == "randint":
        n_samples, clean_dict = clean_args_for_random_iterator(arguments)
        iterator = rdm_uniform_space_iterator(clean_dict, n_samples=n_samples, as_integer=True)
    else:
        raise ValueError(f"Unknown iteration mode: {iteration_mode}, expected 'grid' or 'random'.")
    return iterator


def clean_args_for_grid_iterator(arguments):
    dict_out = OrderedDict()
    for i, arg in enumerate(arguments):
        # 1. extract strings
        splits = arg.split(":")
        if len(splits) == 1:
            key = f"param_{i}"
            values = list(splits[0].split(","))
        elif len(splits) == 2:
            key = splits[0]
            values = list(splits[1].split(","))
        else:
            raise ValueError(f"Too many ':' in your parameter space expression: {arg}")
        # 2. append stop and step default values if needed
        assert len(values) <= 3, f"Expected less or as much as 3 values for space definition, ex 1,2,3, got {values}"
        if len(values) == 1:
            values = [0] + values  # push default start value at 0
        if len(values) == 2:
            values.append(1)  # default step value 1
        # 3. convert what can be to numeric values
        new_values = []
        for v in values:
            try:
                new_values.append(float(v))
            except ValueError:
                new_values.append(v)
        dict_out[key] = new_values
    assert len(dict_out.keys()) == len(arguments), f"Some parameters must have been repeated, {dict_out.keys()}"
    return dict_out


def clean_args_for_random_iterator(arguments):
    """
    Given a string of shape 'N [name:]low,high [[name:]low,high]*'
    Args:
        arguments:
    Returns:
        number of
    """
    dict_out = OrderedDict()
    n_samples = int(arguments.pop(0))
    for i, arg in enumerate(arguments):
        # 1. extract strings
        splits = arg.split(":")
        if len(splits) == 1:
            key = f"param_{i}"
            values = list(splits[0].split(","))
        elif len(splits) == 2:  # named parameter
            key = splits[0]
            values = list(splits[1].split(","))
        else:
            raise ValueError(f"Too many ':' in your parameter space expression: {arg}")
        # 2. convert values to the right type
        assert len(values) == 2, f"Expected [low, high] for this element {key}, got {values}"
        new_values = [float(values[0]), float(values[1])]
        if new_values[0] >= new_values[1]:
            raise ValueError(f"Expected low < high, got low:{new_values[0]}, high:{new_values[1]}")
        dict_out[key] = new_values
    return n_samples, dict_out


ITERATORS = {"grid": relative_grid_iterator,
             "random": rdm_uniform_space_iterator}


def get_random_subset(data: [tuple | list]) -> list:
    """
    Randomly select a subset of the given data
    """
    out = []
    for el in data:
        # random coin flip
        if randint(0, 1) == 0:
            out.append(el)
    return out


def iter_euler_rot(n_x, n_y, n_z, avoid_mirror=False):
    m = 2 if avoid_mirror else 1
    r_x = [-180 + i * (360 / n_x) for i in range(n_x)]
    r_y = [-90 + i * (180 / n_y) for i in range(n_y)]
    r_z = [-180 + i * (360 / n_z) for i in range(n_z)]
    for x, y, z in product(r_x, r_y, r_z):
        yield [x / m, y / m, z / m]
