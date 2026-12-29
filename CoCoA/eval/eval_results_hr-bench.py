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
    all_call = {}

    for info in infos:
        category = info['category']

        if category not in all_acc:
            all_acc[category] = []
            all_pop[category] = []
            all_call[category] = []

        for ans, cho in zip(info['answer'], info['output']):
            x = ''
            if len(cho) == 1:
                x = cho[0]
            else:
                for c in cho:
                    if c in ['A', 'B', 'C', 'D']:
                        x = c
                        break

            all_acc[category].append(ans == x)

        if 'num_pop' not in info:
            info['num_pop'] = [0]
        all_pop[category].extend(info['num_pop'])

        all_call[category].append(info.get('model_call_count', 0))

    total_acc = []
    total_pop = []
    total_call = []

    for category in all_acc:
        print(category)

        acc = 100 * np.mean(all_acc[category])
        print("acc:", acc)

        if len(all_pop[category]) == 0:
            all_pop[category].append(0)
        pop = np.mean(all_pop[category])
        print("pop:", pop)

        if len(all_call[category]) == 0:
            all_call[category].append(0)
        call = np.mean(all_call[category])
        print(f"model_call_count (avg per question): {call:.2f}")

        total_acc.extend(all_acc[category])
        total_pop.extend(all_pop[category])
        total_call.extend(all_call[category])
        print('=' * 50)

    print("total acc:", 100 * np.mean(total_acc))
    print("total pop:", np.mean(total_pop))

    avg_call_per_question = np.sum(total_call) / len(infos)
    print(f"total model_call_count (avg per question): {avg_call_per_question:.2f}")
