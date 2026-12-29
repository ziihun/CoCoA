import argparse
import json
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-file", type=str, required=True)
    args = parser.parse_args()

    infos = []
    with open(args.answers_file, 'r') as f:
        for line in f:
            infos.append(json.loads(line))
    print("len:", len(infos))
    
    all_acc = {}
    all_pop = {}
    all_model_calls = {}
    
    for info in infos:
        if info['test_type'] not in all_acc:
            all_acc[info['test_type']] = []
            all_pop[info['test_type']] = []
            all_model_calls[info['test_type']] = [] 
        
        all_acc[info['test_type']].append(info['output'] == 0)
        if 'num_pop' not in info:
            info['num_pop'] = [0]
        all_pop[info['test_type']].extend(info['num_pop'])
        all_model_calls[info['test_type']].append(info.get('model_call_count', 0)) 

    total_acc = []
    total_pop = []
    total_model_calls = []

    for test_type in all_acc:
        print(test_type)
        print("acc:", 100 * np.mean(all_acc[test_type]))
        print("pop:", np.mean(all_pop[test_type]))
        print("model_call_count:", np.mean(all_model_calls[test_type]))  
        total_acc.extend(all_acc[test_type])
        total_pop.extend(all_pop[test_type])
        total_model_calls.extend(all_model_calls[test_type])
        print('=' * 50)

    print("total acc:", 100 * np.mean(total_acc))
    print("total pop:", np.mean(total_pop))
    print("total model_call_count:", np.mean(total_model_calls)) 
