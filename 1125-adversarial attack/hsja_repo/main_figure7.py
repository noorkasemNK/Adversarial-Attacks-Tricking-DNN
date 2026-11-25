"""
Create Figure 7-style trajectory visualizations for HopSkipJumpAttack.
Automatically loads CIFAR-10 images - no need to provide image links!
"""
from __future__ import absolute_import, division, print_function 

from build_model import ImageModel 
from load_data import ImageData, split_data
from hsja_trajectory import hsja_trajectory, QUERY_CHECKPOINTS
import numpy as np
import os
import argparse
try:
    from scipy.misc import imsave
except ImportError:
    try:
        from imageio import imwrite as imsave
    except ImportError:
        from PIL import Image
        def imsave(filename, arr):
            # Handle both [0,1] and [0,255] ranges
            if arr.max() <= 1.0:
                arr = (arr * 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)
            Image.fromarray(arr).save(filename)

def create_trajectory_grid(sample, init_perturbed, trajectory_dict, perturbed):
    """
    Create a grid visualization like Figure 7.
    Columns: initialization, 100, 200, 500, 1K, 2K, 5K, 10K, 25K, original
    """
    # Create columns list
    cols = []
    
    # 1st column: Initialization (after blended with original image)
    cols.append(init_perturbed)
    
    # 2nd-9th columns: Images at query checkpoints
    for checkpoint in QUERY_CHECKPOINTS:
        if checkpoint in trajectory_dict:
            cols.append(trajectory_dict[checkpoint])
        else:
            # Use final if checkpoint not reached
            cols.append(perturbed)
    
    # 10th column: Original image
    cols.append(sample)
    
    # Add spacers between columns for better visualization
    spacer = np.zeros((sample.shape[0], 8, 3))
    result_cols = []
    for i, col in enumerate(cols):
        result_cols.append(col)
        if i < len(cols) - 1:  # Don't add spacer after last column
            result_cols.append(spacer)
    
    # Stack horizontally
    grid = np.concatenate(result_cols, axis=1)
    return grid


def attack_with_trajectory(args):
    """Run attack and save trajectory visualizations like Figure 7"""
    
    # Load data and model
    data_model = args.dataset_name + args.model_name
    dataset = ImageData(args.dataset_name)
    x_test, y_test = dataset.x_val, dataset.y_val
    model = ImageModel(args.model_name, args.dataset_name, train=False, load=True)

    # Split data
    x_train, y_train, x_test, y_test = split_data(x_test, y_test, model, 
        num_classes=model.num_classes, split_rate=0.5, 
        sample_per_class=min([max([200, args.num_samples // 10 * 3]), 1000]))

    # Setup for targeted attack if needed
    if args.attack_type == 'targeted':
        label_train = np.argmax(y_train, axis=1)
        label_test = np.argmax(y_test, axis=1)
        x_train_by_class = [x_train[label_train == i] for i in range(model.num_classes)]
        np.random.seed(0)
        target_labels = [np.random.choice([j for j in range(model.num_classes) if j != label]) 
                         for label in label_test]
        target_img_ids = [np.random.choice(len(x_train_by_class[target_label])) 
                          for target_label in target_labels]
        target_images = [x_train_by_class[target_labels[j]][target_img_id] 
                        for j, target_img_id in enumerate(target_img_ids)]
    else:
        target_labels = [None] * len(x_test)
        target_images = [None] * len(x_test)

    # Create output directory
    traj_dir = f'{data_model}/trajectories'
    if not os.path.exists(traj_dir):
        os.mkdir(traj_dir)

    # Setup parameters
    params_base = {
        'clip_max': 1.0, 'clip_min': 0.0,
        'gamma': 1.0,
        'd': int(np.prod(x_test[0].shape)),
        'stepsize_search': args.stepsize_search,
        'max_num_evals': 1e4,
        'init_num_evals': 100,
    }
    
    if args.constraint == 'l2':
        params_base['theta'] = params_base['gamma'] / (np.sqrt(params_base['d']) * params_base['d'])
    else:
        params_base['theta'] = params_base['gamma'] / (params_base['d'] ** 2)

    # Attack each sample
    for i, sample in enumerate(x_test[:args.num_samples]):
        label = np.argmax(y_test[i])
        target_label = target_labels[i] if args.attack_type == 'targeted' else None
        target_image = target_images[i] if args.attack_type == 'targeted' else None

        print(f'\n{"="*60}')
        print(f'Attacking sample {i+1}/{args.num_samples} (label: {label})...')
        print(f'{"="*60}')

        # Initialize (we'll use the trajectory version for initialization)
        # But we need to create a simple wrapper for initialization
        from hsja import initialize, binary_search_batch
        
        params = params_base.copy()
        params.update({
            'shape': sample.shape,
            'original_label': label,
            'target_label': target_label,
            'target_image': target_image,
            'constraint': args.constraint,
            'cur_iter': 0,
        })
        
        init_perturbed = initialize(model, sample, params)
        init_perturbed, _ = binary_search_batch(sample, 
            np.expand_dims(init_perturbed, 0), 
            model, 
            params)

        # Run attack with trajectory tracking
        perturbed, trajectory, total_queries = hsja_trajectory(model, 
            sample, 
            clip_max=1, 
            clip_min=0, 
            constraint=args.constraint, 
            num_iterations=args.num_iterations, 
            gamma=1.0, 
            target_label=target_label, 
            target_image=target_image, 
            stepsize_search=args.stepsize_search, 
            max_num_evals=1e4,
            init_num_evals=100,
            verbose=True)

        print(f'\nTotal queries: {total_queries}')
        print(f'Checkpoints reached: {list(trajectory.keys())}')

        # Create trajectory visualization grid (like Figure 7)
        trajectory_grid = create_trajectory_grid(sample, init_perturbed, trajectory, perturbed)

        # Save
        filename = f'{traj_dir}/{args.attack_type}_{args.constraint}_{i:02d}.jpg'
        imsave(filename, trajectory_grid)
        print(f'✓ Saved trajectory to {filename}')

    print(f'\n{"="*60}')
    print(f'✓ All trajectories saved to {traj_dir}/')
    print(f'  Each image shows: [Init] | [100] | [200] | [500] | [1K] | [2K] | [5K] | [10K] | [25K] | [Original]')
    print(f'{"="*60}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HSJA with trajectory visualization (Figure 7-style)')

    parser.add_argument('--dataset_name', type=str, choices=['cifar10'], default='cifar10',
                        help='Dataset name (only CIFAR-10 supported)')
    parser.add_argument('--model_name', type=str, choices=['resnet'], default='resnet',
                        help='Model name')
    parser.add_argument('--constraint', type=str, choices=['l2', 'linf'], default='l2',
                        help='Constraint type (l2 or linf)')
    parser.add_argument('--attack_type', type=str, choices=['targeted', 'untargeted'], 
                        default='untargeted',
                        help='Attack type: targeted or untargeted')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of samples to attack')
    parser.add_argument('--num_iterations', type=int, default=200,
                        help='Number of iterations (more = more queries, better trajectories)')
    parser.add_argument('--stepsize_search', type=str, 
        choices=['geometric_progression', 'grid_search'], 
        default='geometric_progression',
        help='Step size search method')

    args = parser.parse_args()

    # Create directories
    data_model = args.dataset_name + args.model_name
    if not os.path.exists(data_model):
        os.mkdir(data_model)
    if not os.path.exists(f'{data_model}/trajectories'):
        os.mkdir(f'{data_model}/trajectories')

    attack_with_trajectory(args)

