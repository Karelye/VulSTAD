from datetime import datetime
import argparse
import warnings
import yaml
import os
import random
import numpy as np
import torch
import pandas as pd

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--label_rate", required=True, help="label rate")
parser.add_argument("--dataset", required=True, help="select dataset")
parser.add_argument("--base_model", required=True, help="base model")
parser.add_argument("--stopper_mode", required=True, help="stopper mode")
parser.add_argument("--cross_val", action='store_true', default=False, help="cross validation")

args = vars(parser.parse_args())
if args['base_model'] == 'LineVul':
    from LineVul_SSVD.train_student import train_student
else:
    from ReVeal_SSVD.train_student import train_student

os.environ['TOKENIZERS_PARALLELISM'] = 'False'


def build_student():
    def setup_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    with open(f'{args["base_model"]}_SSVD/config.yaml', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    setup_seed(config['train']['random_seed'])

    config['data']['label_rate'] = args['label_rate']
    config['data']['ssl_data_path'] = f'{args["base_model"]}_SSVD/ssl_data/{args["dataset"]}'
    config['train']['stopper_mode'] = args['stopper_mode']

    for slice_num in range(5):
        config['data']['slice'] = slice_num
        job_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        ckpt_path = f'{config["data"]["ckpt_path"]}/{args["dataset"]}/slice_{slice_num}/{args["label_rate"]}/{job_name}'
        excel_path = f'{config["data"]["ckpt_path"]}/excels/{args["dataset"]}/slice_{slice_num}/{args["label_rate"]}'

        if not os.path.exists(ckpt_path):
            os.makedirs(ckpt_path)
        with open(f'{ckpt_path}/config.yaml', 'w', encoding='utf-8') as f:
            yaml.dump(data=config, stream=f)
        if not os.path.exists(excel_path):
            os.makedirs(excel_path)
        
        df = pd.DataFrame(columns=['type', 'acc', 'precision', 'recall', 'f1', 'mcc', 'auc', 'kappa', 'tp', 'fp', 'tn', 'fn'])
        excel_path = f'{excel_path}/{job_name}.xlsx'
        df.to_excel(excel_path, index=False, sheet_name='Sheet1')

        teacher_path = f'{args["base_model"]}_SSVD/teachers/{args["dataset"]}/slice_{slice_num}/{args["label_rate"]}/best_teacher.pth'

        try:
            train_student(ckpt_path, excel_path, teacher_path, config)
        except Exception as e:
            print("An error occurred:", str(e))

        if not args['cross_val']:
            break


if __name__ == '__main__':
    build_student()
