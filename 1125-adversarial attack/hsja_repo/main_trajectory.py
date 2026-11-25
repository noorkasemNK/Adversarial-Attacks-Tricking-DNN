"""
Modified main.py to create trajectory visualizations like Figure 7
Shows adversarial images at different query counts: 100, 200, 500, 1K, 2K, 5K, 10K, 25K
"""
from __future__ import absolute_import, division, print_function 

from build_model import ImageModel 
from load_data import ImageData, split_data
from hsja import hsja
import numpy as np
import tensorflow as tf
import sys
import os
import pickle
import argparse
import scipy
import itertools

# Query checkpoints for trajectory visualization
QUERY_CHECKPOINTS = [100, 200, 500, 1000, 2000, 5000, 10000, 25000]

def hsja_with_trajectory(model, sample, clip_max=1, clip_min=0, constraint='l2', 
                        num_iterations=64, gamma=1.0, target_label=None, 
                        target_image=None, stepsize_search='geometric_progression',
                        max_num_evals=1e4, init_num_evals=100, verbose=True):
    """
    Modified HSJA that saves intermediate results at query checkpoints.
    Returns: (final_perturbed, trajectory_dict)
    where trajectory_dict contains images at different query counts
    """
    from hsja import initialize, binary_search_batch, compute_distance, select_delta, approximate_gradient, geometric_progression
    
    original_label = np.argmax(model.predict(sample))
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

    if params['constraint'] == 'l2':
        params['theta'] = params['gamma'] / (np.sqrt(params['d']) * params['d'])
    else:
        params['theta'] = params['gamma'] / (params['d'] ** 2)
        
    # Initialize
    perturbed = initialize(model, sample, params)
    perturbed, dist_post_update = binary_search_batch(sample, 
        np.expand_dims(perturbed, 0), 
        model, 
        params)
    dist = compute_distance(perturbed, sample, constraint)

    # Track query count and trajectory
    query_count = 0
    trajectory = {}
    next_checkpoint_idx = 0
    
    # Count initial queries
    query_count += 1  # Initial prediction
    query_count += len(np.expand_dims(perturbed, 0))  # Binary search queries
    
    for j in np.arange(params['num_iterations']):
        params['cur_iter'] = j + 1

        delta = select_delta(params, dist_post_update)
        num_evals = int(params['init_num_evals'] * np.sqrt(j+1))
        num_evals = int(min([num_evals, params['max_num_evals']]))

        # Approximate gradient
        gradf = approximate_gradient(model, perturbed, num_evals, 
            delta, params)
        query_count += num_evals  # Gradient estimation queries

        # Update step size
        if stepsize_search == 'geometric_progression':
            stepsize = geometric_progression(model, perturbed, gradf, dist, 
                params, init_stepsize=1.0)
        else:
            raise ValueError("Only geometric_progression is supported")
        
        query_count += params['init_num_evals']  # Stepsize search queries
        
        # Update perturbation
        if constraint == 'l2':
            new_perturbed = perturbed + stepsize * gradf
            new_perturbed = np.clip(new_perturbed, clip_min, clip_max)
        else:  # linf
            new_perturbed = perturbed + stepsize * np.sign(gradf)
            new_perturbed = np.clip(new_perturbed, clip_min, clip_max)
        
        # Project to boundary
        new_perturbed, dist_post_update = binary_search_batch(sample, 
            np.expand_dims(new_perturbed, 0), 
            model, 
            params)
        query_count += len(np.expand_dims(new_perturbed, 0))  # Binary search queries
        
        dist = compute_distance(new_perturbed, sample, constraint)
        perturbed = new_perturbed
        
        # Check if we've reached a checkpoint
        while (next_checkpoint_idx < len(QUERY_CHECKPOINTS) and 
               query_count >= QUERY_CHECKPOINTS[next_checkpoint_idx]):
            checkpoint = QUERY_CHECKPOINTS[next_checkpoint_idx]
            trajectory[checkpoint] = perturbed.copy()
            next_checkpoint_idx += 1
            if verbose:
                print(f"  Checkpoint reached: {checkpoint} queries")
    
    return perturbed, trajectory

def construct_model_and_data(args):
    """Load model and data on which the attack is carried out."""
    data_model = args.dataset_name + args.model_name
    dataset = ImageData(args.dataset_name)
    x_test, y_test = dataset.x_val, dataset.y_val
    reference = - dataset.x_train_mean
    model = ImageModel(args.model_name, args.dataset_name, 
        train = False, load = True)

    x_train, y_train, x_test, y_test = split_data(x_test, y_test, model, 
        num_classes = model.num_classes, split_rate = 0.5, 
        sample_per_class = np.min([np.max([200, args.num_samples // 10 * 3]),
         1000]))

    outputs = {'data_model': data_model,
                'x_test': x_test,
                'y_test': y_test,
                'model': model,
                'clip_max': 1.0,
                'clip_min': 0.0
                }

    if args.attack_type == 'targeted':
        label_train = np.argmax(y_train, axis = 1)
        label_test = np.argmax(y_test, axis = 1)
        x_train_by_class = [x_train[label_train == i] for i in range(model.num_classes)]
        target_img_by_class = np.array([x_train_by_class[i][0] for i in range(model.num_classes)])
        np.random.seed(0)
        target_labels = [np.random.choice([j for j in range(model.num_classes) if j != label]) for label in label_test]
        target_img_ids = [np.random.choice(len(x_train_by_class[target_label])) for target_label in target_labels]
        target_images = [x_train_by_class[target_labels[j]][target_img_id] for j, target_img_id in enumerate(target_img_ids)]
        outputs['target_labels'] = target_labels
        outputs['target_images'] = target_images

    return outputs


def attack(args):
    outputs = construct_model_and_data(args)
    data_model = outputs['data_model']
    x_test = outputs['x_test']
    y_test = outputs['y_test']
    model = outputs['model']
    clip_max = outputs['clip_max']
    clip_min = outputs['clip_min']
    if args.attack_type == 'targeted':
        target_labels = outputs['target_labels']
        target_images = outputs['target_images']

    # Create trajectory directory
    traj_dir = f'{data_model}/trajectories'
    if not os.path.exists(traj_dir):
        os.mkdir(traj_dir)

    for i, sample in enumerate(x_test[:args.num_samples]):
        label = np.argmax(y_test[i])

        if args.attack_type == 'targeted':
            target_label = target_labels[i]
            target_image = target_images[i]
        else:
            target_label = None
            target_image = None

        print(f'Attacking sample {i+1}/{args.num_samples} (label: {label})...')

        # Get initialization
        from hsja import initialize, binary_search_batch
        params = {'clip_max': clip_max, 'clip_min': clip_min, 
                  'shape': sample.shape,
                  'original_label': label, 
                  'target_label': target_label,
                  'target_image': target_image, 
                  'constraint': args.constraint,
                  'num_iterations': args.num_iterations, 
                  'gamma': 1.0, 
                  'd': int(np.prod(sample.shape)), 
                  'stepsize_search': args.stepsize_search,
                  'max_num_evals': 1e4,
                  'init_num_evals': 100,
                  'verbose': False}
        
        if args.constraint == 'l2':
            params['theta'] = params['gamma'] / (np.sqrt(params['d']) * params['d'])
        else:
            params['theta'] = params['gamma'] / (params['d'] ** 2)
        
        init_perturbed = initialize(model, sample, params)
        init_perturbed, _ = binary_search_batch(sample, 
            np.expand_dims(init_perturbed, 0), 
            model, 
            params)

        # Run attack with trajectory tracking
        perturbed, trajectory = hsja_with_trajectory(model, 
            sample, 
            clip_max = 1, 
            clip_min = 0, 
            constraint = args.constraint, 
            num_iterations = args.num_iterations, 
            gamma = 1.0, 
            target_label = target_label, 
            target_image = target_image, 
            stepsize_search = args.stepsize_search, 
            max_num_evals = 1e4,
            init_num_evals = 100,
            verbose = True)

        # Create trajectory grid (like Figure 7)
        # Columns: init, 100, 200, 500, 1K, 2K, 5K, 10K, 25K, original
        cols = [init_perturbed]  # Initialization
        for checkpoint in QUERY_CHECKPOINTS:
            if checkpoint in trajectory:
                cols.append(trajectory[checkpoint])
            else:
                # Use final if checkpoint not reached
                cols.append(perturbed)
        cols.append(sample)  # Original image
        
        # Stack images horizontally
        trajectory_grid = np.concatenate(cols, axis=1)
        
        # Save trajectory
        filename = f'{traj_dir}/{args.attack_type}_{args.constraint}_{i}.jpg'
        scipy.misc.imsave(filename, trajectory_grid)
        print(f'  Saved trajectory to {filename}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', type = str, 
        choices = ['cifar10'], 
        default = 'cifar10') 

    parser.add_argument('--model_name', type = str, 
        choices = ['resnet'], 
        default = 'resnet') 

    parser.add_argument('--constraint', type = str, 
        choices = ['l2', 'linf'], 
        default = 'l2') 

    parser.add_argument('--attack_type', type = str, 
        choices = ['targeted', 'untargeted'], 
        default = 'untargeted') 

    parser.add_argument('--num_samples', type = int, 
        default = 5) 

    parser.add_argument('--num_iterations', type = int, 
        default = 200)  # Increased for more query checkpoints
    
    parser.add_argument('--stepsize_search', type = str, 
        choices = ['geometric_progression', 'grid_search'], 
        default = 'geometric_progression')

    args = parser.parse_args()

    data_model = args.dataset_name + args.model_name
    if not os.path.exists(data_model):
        os.mkdir(data_model)
    if not os.path.exists(f'{data_model}/trajectories'):
        os.mkdir(f'{data_model}/trajectories')

    attack(args)


