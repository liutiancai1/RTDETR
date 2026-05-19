"""by lyuwenyu
"""

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import argparse

import src.misc.dist as dist 
from src.core import YAMLConfig 
from src.solver import TASKS


def main(args, ) -> None:
    '''main
    '''
    dist.init_distributed()
    dist.set_seed(args.seed, deterministic=args.deterministic)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    cfg_kwargs = dict(
        resume=args.resume,
        use_amp=args.amp,
        tuning=args.tuning,
        save_predictions=args.save_predictions,
    )
    if args.output_dir:
        cfg_kwargs['output_dir'] = args.output_dir

    cfg = YAMLConfig(args.config, **cfg_kwargs)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
    if args.test_only:
        solver.val()
    else:
        solver.fit()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, )
    parser.add_argument('--resume', '-r', type=str, )
    parser.add_argument('--tuning', '-t', type=str, )
    parser.add_argument('--test-only', action='store_true', default=False,)
    parser.add_argument('--amp', action='store_true', default=False,)
    parser.add_argument('--output-dir', type=str,
                        help='override output_dir from config file',)
    parser.add_argument('--save-predictions', action='store_true', default=False,
                        help='save COCO-format bbox predictions during evaluation',)
    parser.add_argument('--seed', type=int, default=42, help='seed, default: 42',)
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help='enable deterministic cudnn behavior for reproducibility',)
    args = parser.parse_args()

    main(args)
