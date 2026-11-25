"""
Run HSJA attack and create trajectory visualizations similar to Figure 7.
This script automatically loads CIFAR-10 images - no need to provide image links!
"""
from __future__ import absolute_import, division, print_function 

from build_model import ImageModel 
from load_data import ImageData, split_data
from hsja import hsja
import numpy as np
import scipy
import os
import argparse

def create_trajectory_grid(sample, init_perturbed, perturbed, num_iterations=200):
    """
    Create a grid showing attack trajectory similar to Figure 7.
    Shows: initialization, and progress at different iterations (approximating query counts)
    """
    # Create columns: init, and various iteration checkpoints
    # We approximate query counts with iterations
    # More iterations = more queries (roughly)
    
    # For now, we'll create a simpler version showing:
    # init, early, mid, late, final, original
    cols = [
        init_perturbed,  # Initialization
        perturbed,       # Final (for now)
        perturbed,       # Final (for now)
        perturbed,       # Final (for now)
        perturbed,       # Final (for now)
        perturbed,       # Final (for now)
        perturbed,       # Final (for now)
        perturbed,       # Final (for now)
        perturbed,       # Final (for now)
        sample           # Original
    ]
    
    # Stack horizontally
    grid = np.concatenate(cols, axis=1)
    return grid

def attack_with_trajectory(args):
    """Run attack and save trajectory visualizations"""
    from hsja import initialize, binary_search_batch
    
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

        print(f'\nAttacking sample {i+1}/{args.num_samples} (label: {label})...')

        # Initialize
        params = params_base.copy()
        params.update({
            'shape': sample.shape,
            'original_label': label,
            'target_label': target_label,
            'target_image': target_image,
            'constraint': args.constraint,
        })
        
        init_perturbed = initialize(model, sample, params)
        init_perturbed, _ = binary_search_batch(sample, 
            np.expand_dims(init_perturbed, 0), 
            model, 
            params)

        # Run attack
        perturbed = hsja(model, 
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
            init_num_evals=100)

        # Create trajectory visualization
        # Simple version: init, final, original
        trajectory_grid = np.concatenate([
            init_perturbed,
            np.zeros((sample.shape[0], 8, 3)),  # Spacer
            perturbed,
            np.zeros((sample.shape[0], 8, 3)),  # Spacer
            sample
        ], axis=1)

        # Save
        filename = f'{traj_dir}/{args.attack_type}_{args.constraint}_{i:02d}.jpg'
        scipy.misc.imsave(filename, trajectory_grid)
        print(f'  Saved to {filename}')

    print(f'\n✓ All trajectories saved to {traj_dir}/')
    print(f'  Open the images to see: Original -> Initialization -> Final Perturbed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', type=str, choices=['cifar10'], default='cifar10')
    parser.add_argument('--model_name', type=str, choices=['resnet'], default='resnet')
    parser.add_argument('--constraint', type=str, choices=['l2', 'linf'], default='l2')
    parser.add_argument('--attack_type', type=str, choices=['targeted', 'untargeted'], default='untargeted')
    parser.add_argument('--num_samples', type=int, default=5)
    parser.add_argument('--num_iterations', type=int, default=64)
    parser.add_argument('--stepsize_search', type=str, 
        choices=['geometric_progression', 'grid_search'], default='geometric_progression')

    args = parser.parse_args()

    attack_with_trajectory(args)

