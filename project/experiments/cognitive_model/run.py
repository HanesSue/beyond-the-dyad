"""CLI equivalent of the main notebook; default is one real held-out-game fold."""

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig
from .data import ObservationDataset
from .runner import run_fold,save_fold,run_leave_one_game_out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--test-games",type=int,nargs="+",default=[12])
    parser.add_argument("--all-folds",action="store_true")
    args=parser.parse_args()
    config=ExperimentConfig(**json.loads(args.config.read_text())) if args.config else ExperimentConfig()
    data=ObservationDataset.load(config)
    if args.all_folds:
        result=run_leave_one_game_out(data,config)
        print(result["macro"].to_string(index=False))
        print("Saved folds:",result["run_paths"])
    else:
        result=run_fold(data,config,test_games=tuple(args.test_games))
        print(result.comparison.to_string(index=False))
        print("Saved:",save_fold(result))


if __name__=="__main__": main()
