import os
import argparse

import pandas as pd

from config_defaults import get_cfg_defaults

def write_file_lists_from_summary(fpath_summary: str, test_ids: list, val_ids: list, dpath_save: str):
    bnames = pd.read_csv(fpath_summary, header=0, index_col=0).index.tolist()
    bnames_test = [bnames[_] for _ in test_ids]
    bnames_val = [bnames[_] for _ in val_ids]
    bnames_train = [_ for _ in bnames if _ not in bnames_test+bnames_val]

    with open(os.path.join(dpath_save, 'list_test.txt'), 'w') as f:
        f.writelines(line + '\n' for line in bnames_test)
    with open(os.path.join(dpath_save, 'list_val.txt'), 'w') as f:
        f.writelines(line + '\n' for line in bnames_val)
    with open(os.path.join(dpath_save, 'list_train.txt'), 'w') as f:
        f.writelines(line + '\n' for line in bnames_train)
    return None

# %% ARGS
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create list_train/val/test.txt from summary.csv according to given indices")
    parser.add_argument("-yaml", required=True, type=str, help="./config.yaml")
    parser.add_argument("-test_ids", required=True, type=int, nargs="+", help="the row index to be used for test, from summary.csv, eg. 0 5")
    parser.add_argument("-val_ids", required=True, type=int, nargs="+", help="the row index to be used for test, from summary.csv, eg. 2")
    parser.add_argument("-dpath_out", required=False, default=None, type=str, help="Alternative dir for saving the lists, default is cfg.DPATH_SAVE, the same directory as summary.txt")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.yaml)
    cfg.freeze()

    isok = input(f"Is summary.csv to be found at {cfg.DPATH_SAVE}? Type 1 for yes, 0 for no: ")
    if bool(isok):
        if args.dpath_out is None:
            args.dpath_out = cfg.DPATH_SAVE
        write_file_lists_from_summary(os.path.join(cfg.DPATH_SAVE, "summary.csv"), args.test_ids, args.val_ids, cfg.DPATH_SAVE)

        print(f"Check out {args.dpath_out}")
