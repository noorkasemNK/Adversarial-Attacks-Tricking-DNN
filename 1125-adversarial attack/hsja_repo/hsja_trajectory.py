"""
Modified HSJA with trajectory tracking for Figure 7-style visualizations.
Tracks query counts and saves intermediate results at checkpoints.
"""
from __future__ import absolute_import, division, print_function
import numpy as np
import hsja as hsja_module

# Query checkpoints for trajectory visualization (like Figure 7)
QUERY_CHECKPOINTS = [100, 200, 500, 1000, 2000, 5000, 10000, 25000]

class QueryCounter:
    """Wrapper to count model queries and save trajectory at checkpoints"""
    def __init__(self, model):
        self.model = model
        self.query_count = 0
        self.trajectory = {}
        self.next_checkpoint_idx = 0
        self.last_image = None
    
    def predict(self, x):
        """Count queries and save trajectory at checkpoints"""
        batch_size = len(x) if len(x.shape) > 1 else 1
        result = self.model.predict(x)
        
        self.query_count += batch_size
        
        # Check if we've reached a checkpoint
        while (self.next_checkpoint_idx < len(QUERY_CHECKPOINTS) and 
               self.query_count >= QUERY_CHECKPOINTS[self.next_checkpoint_idx]):
            checkpoint = QUERY_CHECKPOINTS[self.next_checkpoint_idx]
            # Save the last image that was processed
            if self.last_image is not None:
                self.trajectory[checkpoint] = self.last_image.copy()
            self.next_checkpoint_idx += 1
        
        return result
    
    def set_last_image(self, image):
        """Set the last processed image for checkpoint saving"""
        self.last_image = image.copy()
    
    def get_trajectory(self):
        """Get trajectory dictionary"""
        return self.trajectory.copy()
    
    def get_query_count(self):
        """Get total query count"""
        return self.query_count


def decision_function_with_counter(model_wrapper, images, params):
    """Modified decision_function that uses query counter"""
    images = hsja_module.clip_image(images, params['clip_min'], params['clip_max'])
    prob = model_wrapper.predict(images)
    if params['target_label'] is None:
        return np.argmax(prob, axis=1) != params['original_label'] 
    else:
        return np.argmax(prob, axis=1) == params['target_label']


def initialize_with_counter(model_wrapper, sample, params):
    """Modified initialize that uses query counter"""
    success = 0
    num_evals = 0

    if params['target_image'] is None:
        # Find a misclassified random noise.
        while True:
            random_noise = np.random.uniform(params['clip_min'], 
                params['clip_max'], size=params['shape'])
            success = decision_function_with_counter(model_wrapper, random_noise[None], params)[0]
            num_evals += 1
            if success:
                break
            assert num_evals < 1e4, "Initialization failed! Use a misclassified image as `target_image`"

        # Binary search to minimize l2 distance to original image.
        low = 0.0
        high = 1.0
        while high - low > 0.001:
            mid = (high + low) / 2.0
            blended = (1 - mid) * sample + mid * random_noise 
            success = decision_function_with_counter(model_wrapper, blended[None], params)
            if success:
                high = mid
            else:
                low = mid

        initialization = (1 - high) * sample + high * random_noise 
    else:
        initialization = params['target_image']

    return initialization


def binary_search_batch_with_counter(original_image, perturbed_images, model_wrapper, params, query_counter):
    """Modified binary_search_batch that uses query counter and saves trajectory"""
    # Compute distance between each of perturbed image and original image.
    dists_post_update = np.array([
        hsja_module.compute_distance(
            original_image, 
            perturbed_image, 
            params['constraint']
        ) 
        for perturbed_image in perturbed_images])

    # Choose upper thresholds in binary searchs based on constraint.
    if params['constraint'] == 'linf':
        highs = dists_post_update
        thresholds = np.minimum(dists_post_update * params['theta'], params['theta'])
    else:
        highs = np.ones(len(perturbed_images))
        thresholds = params['theta']

    lows = np.zeros(len(perturbed_images))

    # Call recursive function. 
    while np.max((highs - lows) / thresholds) > 1:
        # projection to mids.
        mids = (highs + lows) / 2.0
        mid_images = hsja_module.project(original_image, perturbed_images, mids, params)

        # Update highs and lows based on model decisions.
        decisions = decision_function_with_counter(model_wrapper, mid_images, params)
        lows = np.where(decisions == 0, mids, lows)
        highs = np.where(decisions == 1, mids, highs)
        
        # Save trajectory at checkpoints
        if len(mid_images) > 0:
            query_counter.set_last_image(mid_images[0])

    out_images = hsja_module.project(original_image, perturbed_images, highs, params)
    
    # Save trajectory at checkpoints
    if len(out_images) > 0:
        query_counter.set_last_image(out_images[0])

    # Compute distance of the output image to select the best choice. 
    dists = np.array([
        hsja_module.compute_distance(
            original_image, 
            out_image, 
            params['constraint']
        ) 
        for out_image in out_images])
    idx = np.argmin(dists)

    dist = dists_post_update[idx]
    out_image = out_images[idx]
    return out_image, dist


def approximate_gradient_with_counter(model_wrapper, sample, num_evals, delta, params):
    """Modified approximate_gradient that uses query counter"""
    clip_max, clip_min = params['clip_max'], params['clip_min']

    # Generate random vectors.
    noise_shape = [num_evals] + list(params['shape'])
    if params['constraint'] == 'l2':
        rv = np.random.randn(*noise_shape)
    elif params['constraint'] == 'linf':
        rv = np.random.uniform(low=-1, high=1, size=noise_shape)

    rv = rv / np.sqrt(np.sum(rv ** 2, axis=(1,2,3), keepdims=True))
    perturbed = sample + delta * rv
    perturbed = hsja_module.clip_image(perturbed, clip_min, clip_max)
    rv = (perturbed - sample) / delta

    # query the model.
    decisions = decision_function_with_counter(model_wrapper, perturbed, params)
    decision_shape = [len(decisions)] + [1] * len(params['shape'])
    fval = 2 * decisions.astype(float).reshape(decision_shape) - 1.0

    # Baseline subtraction (when fval differs)
    if np.mean(fval) == 1.0: # label changes. 
        gradf = np.mean(rv, axis=0)
    elif np.mean(fval) == -1.0: # label not change.
        gradf = - np.mean(rv, axis=0)
    else:
        fval -= np.mean(fval)
        gradf = np.mean(fval * rv, axis=0) 

    # Get the gradient direction.
    gradf = gradf / np.linalg.norm(gradf)

    return gradf


def geometric_progression_for_stepsize_with_counter(x, update, dist, model_wrapper, params):
    """Modified geometric_progression_for_stepsize that uses query counter"""
    epsilon = dist / np.sqrt(params['cur_iter']) 

    def phi(epsilon):
        new = x + epsilon * update
        success = decision_function_with_counter(model_wrapper, new[None], params)
        return success

    while not phi(epsilon):
        epsilon /= 2.0

    return epsilon


def hsja_trajectory(model, 
                    sample, 
                    clip_max=1, 
                    clip_min=0, 
                    constraint='l2', 
                    num_iterations=40, 
                    gamma=1.0, 
                    target_label=None, 
                    target_image=None, 
                    stepsize_search='geometric_progression', 
                    max_num_evals=1e4,
                    init_num_evals=100,
                    verbose=True):
    """
    HSJA with trajectory tracking.
    Returns: (perturbed, trajectory_dict, total_queries)
    where trajectory_dict contains images at query checkpoints.
    """
    # Wrap model to count queries
    query_counter = QueryCounter(model)
    
    # Set parameters
    original_label = np.argmax(query_counter.predict(sample[None]))
    params = {'clip_max': clip_max, 'clip_min': clip_min, 
              'shape': sample.shape,
              'original_label': original_label, 
              'target_label': target_label,
              'target_image': target_image, 
              'constraint': constraint,
              'num_iterations': num_iterations, 
              'gamma': gamma, 
              'd': int(np.prod(sample.shape)), 
              'stepsize_search': stepsize_search,
              'max_num_evals': max_num_evals,
              'init_num_evals': init_num_evals,
              'verbose': verbose,
              }

    # Set binary search threshold.
    if params['constraint'] == 'l2':
        params['theta'] = params['gamma'] / (np.sqrt(params['d']) * params['d'])
    else:
        params['theta'] = params['gamma'] / (params['d'] ** 2)
    
    # Initialize.
    perturbed = initialize_with_counter(query_counter, sample, params)
    query_counter.set_last_image(perturbed)

    # Project the initialization to the boundary.
    perturbed, dist_post_update = binary_search_batch_with_counter(sample, 
        np.expand_dims(perturbed, 0), 
        query_counter, 
        params,
        query_counter)
    dist = hsja_module.compute_distance(perturbed, sample, constraint)
    query_counter.set_last_image(perturbed)

    for j in np.arange(params['num_iterations']):
        params['cur_iter'] = j + 1

        # Choose delta.
        delta = select_delta(params, dist_post_update)

        # Choose number of evaluations.
        num_evals = int(params['init_num_evals'] * np.sqrt(j+1))
        num_evals = int(min([num_evals, params['max_num_evals']]))

        # Approximate gradient.
        gradf = approximate_gradient_with_counter(query_counter, perturbed, num_evals, 
            delta, params)
        query_counter.set_last_image(perturbed)
        
        if params['constraint'] == 'linf':
            update = np.sign(gradf)
        else:
            update = gradf

        # Search step size.
        if params['stepsize_search'] == 'geometric_progression':
            # Find step size.
            epsilon = geometric_progression_for_stepsize_with_counter(perturbed, 
                update, dist, query_counter, params)

            # Update the sample. 
            perturbed = hsja_module.clip_image(perturbed + epsilon * update, 
                clip_min, clip_max)

            # Binary search to return to the boundary. 
            perturbed, dist_post_update = binary_search_batch_with_counter(sample, 
                perturbed[None], query_counter, params, query_counter)
            query_counter.set_last_image(perturbed)

        elif params['stepsize_search'] == 'grid_search':
            # Grid search for stepsize.
            epsilons = np.logspace(-4, 0, num=20, endpoint=True) * dist
            epsilons_shape = [20] + len(params['shape']) * [1]
            perturbeds = perturbed + epsilons.reshape(epsilons_shape) * update
            perturbeds = hsja_module.clip_image(perturbeds, params['clip_min'], params['clip_max'])
            idx_perturbed = decision_function_with_counter(query_counter, perturbeds, params)
            query_counter.set_last_image(perturbed)

            if np.sum(idx_perturbed) > 0:
                # Select the perturbation that yields the minimum distance after binary search.
                perturbed, dist_post_update = binary_search_batch_with_counter(sample, 
                    perturbeds[idx_perturbed], query_counter, params, query_counter)
                query_counter.set_last_image(perturbed)

        # Compute new distance.
        dist = hsja_module.compute_distance(perturbed, sample, constraint)
        
        if verbose and (j+1) % 10 == 0:
            print('iteration: {:d}, {:s} distance {:.4E}, queries: {:d}'.format(
                j+1, constraint, dist, query_counter.get_query_count()))

    return perturbed, query_counter.get_trajectory(), query_counter.get_query_count()


def select_delta(params, dist_post_update):
    """Choose the delta at the scale of distance between x and perturbed sample."""
    if params['cur_iter'] == 1:
        delta = 0.1 * (params['clip_max'] - params['clip_min'])
    else:
        if params['constraint'] == 'l2':
            delta = np.sqrt(params['d']) * params['theta'] * dist_post_update
        elif params['constraint'] == 'linf':
            delta = params['d'] * params['theta'] * dist_post_update
    return delta
